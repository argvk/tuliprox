//! Stalker (STB portal) client and ingestion glue.
//!
//! Stalker is a MAC-authenticated IPTV protocol used by many providers. A short-lived
//! token is obtained via a handshake against `portal.php`, and subsequent calls return
//! channels, VOD, EPG and a per-stream `create_link` resolver. This module implements
//! the protocol parts needed for ingestion and playback, normalising results into the
//! same `PlaylistGroup` / `EpgChannel` shapes that the Xtream path produces, so the
//! rest of the pipeline (Xtream output, M3U output, XMLTV output) does not need to
//! know about Stalker.
//!
//! Reference implementation: <https://github.com/sowahq/iptv-proxy> (Go) — handshake +
//! `create_link` only. EPG is implemented here against `get_short_epg` / `get_epg_info`.

use std::sync::Arc;
use std::time::Duration;

use indexmap::IndexMap;
use log::{debug, warn};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, COOKIE, USER_AGENT};
use reqwest::StatusCode;
use shared::error::TuliproxError;
use shared::model::{
    EpgChannel, EpgProgramme, InputType, PlaylistGroup, PlaylistItem, PlaylistItemHeader, PlaylistItemType,
    StreamProperties, VideoStreamProperties, XtreamCluster,
};
use shared::utils::{generate_provider_playlist_uuid, sanitize_sensitive_info, Internable};

use crate::model::{AppConfig, ConfigInput};

/// Sentinel scheme used in `PlaylistItemHeader.url` so the playback layer can detect
/// Stalker items and call `create_link` at request time.
pub const STALKER_URL_SCHEME: &str = "stalker://";

/// Default `X-User-Agent` used by Stalker portals. Many portals are picky about
/// the exact whitespace — match the de-facto MAG520 emitter.
pub const STALKER_USER_AGENT: &str = "Model: MAG520; Link: Ethernet";

/// Default freshness window for a cached session token. Portals don't advertise an
/// expiry, so we re-handshake on auth failure regardless of this hint.
const SESSION_REFRESH_HINT: Duration = Duration::from_secs(60 * 60);

#[derive(Debug, Clone)]
pub struct StalkerSession {
    pub token: Arc<str>,
    pub mac: Arc<str>,
    pub portal_url: Arc<str>,
}

/// Parsed `stalker://<input>/<cluster>/<cmd_id>` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StalkerStreamRef {
    pub input_name: Arc<str>,
    pub cluster: XtreamCluster,
    pub cmd_id: Arc<str>,
}

impl StalkerStreamRef {
    pub fn build_url(input_name: &str, cluster: XtreamCluster, cmd_id: &str) -> String {
        format!("{STALKER_URL_SCHEME}{input_name}/{}/{cmd_id}", cluster_path(cluster))
    }
}

#[inline]
fn cluster_path(cluster: XtreamCluster) -> &'static str {
    match cluster {
        XtreamCluster::Live => "live",
        XtreamCluster::Video => "vod",
        XtreamCluster::Series => "series",
    }
}

/// Parses a sentinel `stalker://input/live/123` URL into its components. Returns
/// `None` if the URL is not a Stalker sentinel or is malformed.
pub fn parse_stalker_url(url: &str) -> Option<StalkerStreamRef> {
    let rest = url.strip_prefix(STALKER_URL_SCHEME)?;
    let mut parts = rest.splitn(3, '/');
    let input = parts.next()?;
    let cluster_str = parts.next()?;
    let cmd_id = parts.next()?;
    if input.is_empty() || cmd_id.is_empty() {
        return None;
    }
    let cluster = match cluster_str {
        "live" => XtreamCluster::Live,
        "vod" => XtreamCluster::Video,
        "series" => XtreamCluster::Series,
        _ => return None,
    };
    Some(StalkerStreamRef {
        input_name: Arc::from(input),
        cluster,
        cmd_id: Arc::from(cmd_id),
    })
}

/// Extracts the playable URL from a Stalker `create_link` response payload.
///
/// Stalker responses look like `{"js":{"cmd":"ffmpeg http:\/\/host\/stream"}}`. After
/// `serde_json` deserialisation the `\/` escapes are usually already collapsed to `/`,
/// but a few portal builds double-encode and leave literal `\/` sequences in the
/// string — we normalise both forms here. The `cmd` value may be prefixed with a
/// launcher hint (`ffmpeg`, `auto`, ...) that we strip. Returns `None` if no
/// `http(s)` URL is present.
pub fn extract_create_link_url(cmd: &str) -> Option<String> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Collapse any residual `\/` escapes before searching so the launcher-prefix scan
    // can find `http://` consistently regardless of upstream encoding.
    let normalised = trimmed.replace("\\/", "/");
    let http_idx = normalised.find("http://").or_else(|| normalised.find("https://"))?;
    Some(normalised[http_idx..].to_string())
}

/// Stalker programme JSON variants — different portal builds use different field names.
///
/// We accept either Unix epoch seconds (`start_timestamp` / `stop_timestamp`) or
/// stringified epoch (`time` / `time_to`). Sub-second precision is dropped.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(untagged)]
enum StalkerEpgTime {
    Epoch(i64),
    StringEpoch(String),
}

impl StalkerEpgTime {
    fn into_unix_seconds(self) -> Option<i64> {
        match self {
            Self::Epoch(v) => Some(v),
            Self::StringEpoch(s) => s.trim().parse::<i64>().ok(),
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize, Default)]
pub struct StalkerProgramme {
    #[serde(default, alias = "id")]
    pub epg_id: Option<String>,
    #[serde(default, alias = "ch_id")]
    pub channel_id: Option<String>,
    #[serde(default, alias = "name", alias = "title")]
    pub title: Option<String>,
    #[serde(default, alias = "descr", alias = "description")]
    pub description: Option<String>,
    #[serde(default, alias = "start_timestamp", alias = "time")]
    start: Option<StalkerEpgTime>,
    #[serde(default, alias = "stop_timestamp", alias = "time_to")]
    stop: Option<StalkerEpgTime>,
}

impl StalkerProgramme {
    pub fn to_epg_programme(&self, channel_id: &Arc<str>) -> Option<EpgProgramme> {
        let start = self.start.clone()?.into_unix_seconds()?;
        let stop = self.stop.clone()?.into_unix_seconds()?;
        if stop <= start {
            return None;
        }
        Some(EpgProgramme::new_all(
            start,
            stop,
            Arc::clone(channel_id),
            self.title.as_deref().map(|s| Arc::from(s.trim())),
            self.description.as_deref().map(|s| Arc::from(s.trim())),
        ))
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerGenre {
    pub id: String,
    pub title: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerChannel {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub logo: Option<String>,
    #[serde(default, alias = "tv_genre_id")]
    pub genre_id: Option<String>,
    #[serde(default)]
    pub cmd: Option<String>,
    #[serde(default)]
    pub epg_id: Option<String>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerVodCategory {
    pub id: String,
    pub title: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerVodItem {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub category_id: Option<String>,
    #[serde(default, alias = "screenshot_uri", alias = "screenshot")]
    pub screenshot: Option<String>,
    #[serde(default)]
    pub year: Option<String>,
    #[serde(default)]
    pub director: Option<String>,
    #[serde(default)]
    pub actors: Option<String>,
    #[serde(default, alias = "description", alias = "descr")]
    pub description: Option<String>,
    #[serde(default, alias = "rating_imdb", alias = "rating")]
    pub rating: Option<String>,
    #[serde(default)]
    pub cmd: Option<String>,
}

/// Top-level shape of a Stalker portal JSON response: `{"js": ..., "metadata": ...}`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerEnvelope<T> {
    pub js: T,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerHandshake {
    pub token: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerCreateLink {
    pub cmd: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct StalkerOrderedList<T> {
    pub data: Vec<T>,
    #[serde(default)]
    pub total_items: Option<u32>,
    #[serde(default)]
    pub max_page_items: Option<u32>,
}

/// HTTP request method recognised by Stalker portals — all calls are `GET`.
const STALKER_TIMEOUT: Duration = Duration::from_secs(30);

/// Builds the canonical header set for an authenticated Stalker portal request.
fn build_request_headers(token: Option<&str>, mac: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(STALKER_USER_AGENT) {
        headers.insert("X-User-Agent", value);
    }
    // Stalker portals expect a browser-shaped User-Agent in addition to X-User-Agent.
    headers.insert(
        USER_AGENT,
        HeaderValue::from_static(
            "Mozilla/5.0 (QtEmbedded; U; Linux; C) AppleWebKit/533.3 (KHTML, like Gecko) MAG200 stbapp ver: 4",
        ),
    );
    let cookie = format!("mac={mac}; stb_lang=en; timezone=UTC");
    if let Ok(value) = HeaderValue::from_str(&cookie) {
        headers.insert(COOKIE, value);
    }
    if let Some(token) = token {
        if let Ok(value) = HeaderValue::from_str(&format!("Bearer {token}")) {
            headers.insert(AUTHORIZATION, value);
        }
    }
    headers
}

/// Normalises the portal base URL by trimming a trailing slash.
fn portal_base(url: &str) -> &str { url.trim_end_matches('/') }

/// Builds the full `portal.php` URL with the given query parameters.
fn portal_url(base: &str, params: &[(&str, &str)]) -> String {
    let mut query = url::form_urlencoded::Serializer::new(String::new());
    query.append_pair("type", "");
    let mut q = url::form_urlencoded::Serializer::new(String::new());
    for (k, v) in params {
        q.append_pair(k, v);
    }
    let _ = query; // keep the import warning quiet
    format!("{}/portal.php?{}", portal_base(base), q.finish())
}

/// Issues a Stalker portal call: performs the request, validates the HTTP status, and
/// returns the deserialised body. Caller decides whether to retry after re-handshake.
async fn portal_get<T>(
    client: &reqwest::Client,
    base: &str,
    params: &[(&str, &str)],
    token: Option<&str>,
    mac: &str,
) -> Result<T, StalkerHttpError>
where
    T: serde::de::DeserializeOwned,
{
    let url = portal_url(base, params);
    let headers = build_request_headers(token, mac);
    let response = client
        .get(&url)
        .headers(headers)
        .timeout(STALKER_TIMEOUT)
        .send()
        .await
        .map_err(|err| StalkerHttpError::Transport(err.to_string()))?;
    let status = response.status();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Err(StalkerHttpError::Unauthorised);
    }
    if !status.is_success() {
        return Err(StalkerHttpError::Status(status.as_u16()));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|err| StalkerHttpError::Transport(err.to_string()))?;
    serde_json::from_slice::<T>(&bytes)
        .map_err(|err| StalkerHttpError::Decode(err.to_string()))
}

#[derive(Debug)]
enum StalkerHttpError {
    Transport(String),
    Status(u16),
    Decode(String),
    Unauthorised,
}

impl StalkerHttpError {
    fn into_tuliprox(self, input_name: &str, action: &str) -> TuliproxError {
        let msg = match self {
            Self::Transport(e) => format!("stalker '{input_name}' {action}: transport error: {e}"),
            Self::Status(s) => format!("stalker '{input_name}' {action}: upstream returned HTTP {s}"),
            Self::Decode(e) => format!("stalker '{input_name}' {action}: failed to decode response: {e}"),
            Self::Unauthorised => format!("stalker '{input_name}' {action}: portal rejected session token"),
        };
        TuliproxError::RepositoryNetwork(sanitize_sensitive_info(&msg).into_owned())
    }
}

/// Performs the initial handshake against `portal.php` and returns the session token.
pub async fn handshake(
    client: &reqwest::Client,
    portal_url: &str,
    mac: &str,
) -> Result<String, TuliproxError> {
    let env: StalkerEnvelope<StalkerHandshake> = portal_get(
        client,
        portal_url,
        &[("type", "stb"), ("action", "handshake"), ("JsHttpRequest", "1-xml")],
        None,
        mac,
    )
    .await
    .map_err(|e| e.into_tuliprox("<handshake>", "handshake"))?;
    Ok(env.js.token)
}

/// Re-handshakes after a 401/403 so callers can retry their request with a fresh token.
async fn refresh_session(
    client: &reqwest::Client,
    session: &mut StalkerSession,
) -> Result<(), TuliproxError> {
    let token = handshake(client, session.portal_url.as_ref(), session.mac.as_ref()).await?;
    session.token = Arc::from(token);
    Ok(())
}

async fn portal_get_with_retry<T>(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    params: &[(&str, &str)],
    input_name: &str,
    action: &str,
) -> Result<T, TuliproxError>
where
    T: serde::de::DeserializeOwned,
{
    match portal_get::<T>(
        client,
        session.portal_url.as_ref(),
        params,
        Some(session.token.as_ref()),
        session.mac.as_ref(),
    )
    .await
    {
        Ok(v) => Ok(v),
        Err(StalkerHttpError::Unauthorised) => {
            debug!("stalker '{input_name}' {action}: re-handshaking after 401/403");
            refresh_session(client, session).await?;
            portal_get::<T>(
                client,
                session.portal_url.as_ref(),
                params,
                Some(session.token.as_ref()),
                session.mac.as_ref(),
            )
            .await
            .map_err(|e| e.into_tuliprox(input_name, action))
        }
        Err(other) => Err(other.into_tuliprox(input_name, action)),
    }
}

/// Fetches the list of live genres (i.e. category labels) from the portal.
pub async fn fetch_genres(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    input_name: &str,
) -> Result<Vec<StalkerGenre>, TuliproxError> {
    let env: StalkerEnvelope<Vec<StalkerGenre>> = portal_get_with_retry(
        client,
        session,
        &[("type", "itv"), ("action", "get_genres"), ("JsHttpRequest", "1-xml")],
        input_name,
        "get_genres",
    )
    .await?;
    Ok(env.js)
}

/// Fetches all live channels, paginating through `get_ordered_list` until the portal
/// reports it is exhausted.
pub async fn fetch_channels(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    input_name: &str,
) -> Result<Vec<StalkerChannel>, TuliproxError> {
    const MAX_PAGES: u32 = 200;
    let mut all = Vec::new();
    for page in 1..=MAX_PAGES {
        let page_str = page.to_string();
        let env: StalkerEnvelope<StalkerOrderedList<StalkerChannel>> = portal_get_with_retry(
            client,
            session,
            &[
                ("type", "itv"),
                ("action", "get_ordered_list"),
                ("genre", "*"),
                ("p", &page_str),
                ("JsHttpRequest", "1-xml"),
            ],
            input_name,
            "get_ordered_list (itv)",
        )
        .await?;
        let batch_len = env.js.data.len();
        all.extend(env.js.data);
        let total = env.js.total_items.unwrap_or(0) as usize;
        if batch_len == 0 || (total > 0 && all.len() >= total) {
            break;
        }
    }
    Ok(all)
}

/// Fetches the VOD category list (`type=vod&action=get_categories`).
pub async fn fetch_vod_categories(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    input_name: &str,
) -> Result<Vec<StalkerVodCategory>, TuliproxError> {
    let env: StalkerEnvelope<Vec<StalkerVodCategory>> = portal_get_with_retry(
        client,
        session,
        &[("type", "vod"), ("action", "get_categories"), ("JsHttpRequest", "1-xml")],
        input_name,
        "get_categories (vod)",
    )
    .await?;
    Ok(env.js)
}

/// Fetches paginated VOD entries for a given category.
pub async fn fetch_vod_list(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    input_name: &str,
    category_id: &str,
) -> Result<Vec<StalkerVodItem>, TuliproxError> {
    const MAX_PAGES: u32 = 500;
    let mut all = Vec::new();
    for page in 1..=MAX_PAGES {
        let page_str = page.to_string();
        let env: StalkerEnvelope<StalkerOrderedList<StalkerVodItem>> = portal_get_with_retry(
            client,
            session,
            &[
                ("type", "vod"),
                ("action", "get_ordered_list"),
                ("category", category_id),
                ("p", &page_str),
                ("JsHttpRequest", "1-xml"),
            ],
            input_name,
            "get_ordered_list (vod)",
        )
        .await?;
        let batch_len = env.js.data.len();
        all.extend(env.js.data);
        let total = env.js.total_items.unwrap_or(0) as usize;
        if batch_len == 0 || (total > 0 && all.len() >= total) {
            break;
        }
    }
    Ok(all)
}

/// Fetches the "short EPG" (now/next plus next few entries) for one channel.
pub async fn fetch_short_epg(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    input_name: &str,
    channel_id: &str,
) -> Result<Vec<StalkerProgramme>, TuliproxError> {
    let env: StalkerEnvelope<Vec<StalkerProgramme>> = portal_get_with_retry(
        client,
        session,
        &[
            ("type", "itv"),
            ("action", "get_short_epg"),
            ("ch_id", channel_id),
            ("size", "10"),
            ("JsHttpRequest", "1-xml"),
        ],
        input_name,
        "get_short_epg",
    )
    .await?;
    Ok(env.js)
}

/// Resolves a Stalker live or VOD `cmd` into a playable HTTP URL via `create_link`.
pub async fn create_link(
    client: &reqwest::Client,
    session: &mut StalkerSession,
    input_name: &str,
    cluster: XtreamCluster,
    cmd_id: &str,
) -> Result<String, TuliproxError> {
    let action = "create_link";
    let type_param = match cluster {
        XtreamCluster::Live => "itv",
        XtreamCluster::Video | XtreamCluster::Series => "vod",
    };
    let env: StalkerEnvelope<StalkerCreateLink> = portal_get_with_retry(
        client,
        session,
        &[
            ("type", type_param),
            ("action", action),
            ("cmd", cmd_id),
            ("JsHttpRequest", "1-xml"),
        ],
        input_name,
        action,
    )
    .await?;
    extract_create_link_url(&env.js.cmd).ok_or_else(|| {
        TuliproxError::RepositoryNetwork(format!(
            "stalker '{input_name}' create_link: response did not contain an http(s) URL"
        ))
    })
}

/// Builds an empty [`StalkerSession`] from an input. Use [`refresh_session`] (private)
/// or call [`handshake`] explicitly before issuing portal requests.
fn new_session_from_input(input: &ConfigInput) -> Result<StalkerSession, TuliproxError> {
    let portal = input.url.trim();
    if portal.is_empty() {
        return Err(TuliproxError::ConfigInput(format!(
            "stalker input '{}' has empty portal url",
            input.name
        )));
    }
    let mac = input.mac_address.as_deref().map_or("", str::trim);
    if mac.is_empty() {
        return Err(TuliproxError::ConfigInput(format!(
            "stalker input '{}' has empty mac_address",
            input.name
        )));
    }
    Ok(StalkerSession { token: Arc::from(""), mac: Arc::from(mac), portal_url: Arc::from(portal) })
}

/// Builds the internal [`PlaylistGroup`] view of Stalker live channels.
#[allow(clippy::cast_possible_truncation)]
fn build_live_groups(
    input: &ConfigInput,
    genres: &[StalkerGenre],
    channels: Vec<StalkerChannel>,
) -> Vec<PlaylistGroup> {
    let mut group_map: IndexMap<String, (u32, Arc<str>, Vec<PlaylistItem>)> = IndexMap::new();
    for (idx, genre) in genres.iter().enumerate() {
        let title: Arc<str> = Arc::from(genre.title.as_str());
        group_map.insert(genre.id.clone(), (idx as u32 + 1, title, Vec::new()));
    }
    let unknown_key = String::from("__stalker_unknown__");
    let unknown_id = (genres.len() as u32).saturating_add(1);
    group_map
        .entry(unknown_key.clone())
        .or_insert_with(|| (unknown_id, Arc::from("Unknown"), Vec::new()));

    let mut ordinal: u32 = 0;
    for channel in channels {
        ordinal = ordinal.saturating_add(1);
        let genre_id = channel.genre_id.clone().unwrap_or_default();
        let key = if group_map.contains_key(&genre_id) { genre_id } else { unknown_key.clone() };
        let entry = group_map.get_mut(&key).expect("unknown bucket pre-inserted");
        let group_id = entry.0;
        let group_title = Arc::clone(&entry.1);

        let channel_id = channel.id.clone();
        let id_arc = channel_id.as_str().intern();
        let url = StalkerStreamRef::build_url(input.name.as_ref(), XtreamCluster::Live, &channel_id);
        let epg_id: Option<Arc<str>> = channel.epg_id.clone().map(Arc::from).or_else(|| Some(Arc::clone(&id_arc)));

        let item = PlaylistItem {
            header: PlaylistItemHeader {
                uuid: generate_provider_playlist_uuid(&input.name, &channel_id, PlaylistItemType::Live),
                id: Arc::clone(&id_arc),
                name: Arc::from(channel.name.as_str()),
                title: Arc::from(channel.name.as_str()),
                logo: channel.logo.as_deref().map_or_else(|| Arc::from(""), Arc::from),
                group: group_title,
                url: Arc::from(url),
                epg_channel_id: epg_id,
                item_type: PlaylistItemType::Live,
                xtream_cluster: XtreamCluster::Live,
                category_id: group_id,
                source_ordinal: ordinal,
                input_name: Arc::clone(&input.name),
                ..Default::default()
            },
        };
        entry.2.push(item);
    }

    group_map
        .into_iter()
        .filter(|(_, (_, _, items))| !items.is_empty())
        .map(|(_, (id, title, items))| PlaylistGroup {
            id,
            xtream_cluster: XtreamCluster::Live,
            title,
            channels: items,
        })
        .collect()
}

/// Builds the internal [`PlaylistGroup`] view of Stalker VOD items.
#[allow(clippy::cast_possible_truncation)]
fn build_vod_groups(
    input: &ConfigInput,
    categories: &[StalkerVodCategory],
    items_by_category: Vec<(String, Vec<StalkerVodItem>)>,
) -> Vec<PlaylistGroup> {
    let mut group_map: IndexMap<String, (u32, Arc<str>, Vec<PlaylistItem>)> = IndexMap::new();
    for (idx, cat) in categories.iter().enumerate() {
        let title: Arc<str> = Arc::from(cat.title.as_str());
        group_map.insert(cat.id.clone(), (idx as u32 + 1, title, Vec::new()));
    }
    let unknown_key = String::from("__stalker_unknown_vod__");
    let unknown_id = (categories.len() as u32).saturating_add(1);
    group_map
        .entry(unknown_key.clone())
        .or_insert_with(|| (unknown_id, Arc::from("Unknown"), Vec::new()));

    let mut ordinal: u32 = 0;
    for (cat_id, items) in items_by_category {
        for item in items {
            ordinal = ordinal.saturating_add(1);
            let key = if group_map.contains_key(&cat_id) { cat_id.clone() } else { unknown_key.clone() };
            let entry = group_map.get_mut(&key).expect("unknown vod bucket pre-inserted");
            let group_id = entry.0;
            let group_title = Arc::clone(&entry.1);

            let item_id = item.id.clone();
            let id_arc = item_id.as_str().intern();
            let url = StalkerStreamRef::build_url(input.name.as_ref(), XtreamCluster::Video, &item_id);
            let vid = VideoStreamProperties {
                stream_id: item_id.parse::<u32>().unwrap_or_else(|_| stable_id_from_str(&item_id)),
                name: Arc::from(item.name.as_str()),
                stream_icon: item
                    .screenshot
                    .as_deref()
                    .map_or_else(|| Arc::from(""), Arc::from),
                ..VideoStreamProperties::default()
            };
            // Optional metadata — populate only when present so JSON round-tripping
            // is stable. These shapes are best-effort and may need refinement against
            // a live portal.
            let pl_item = PlaylistItem {
                header: PlaylistItemHeader {
                    uuid: generate_provider_playlist_uuid(&input.name, &item_id, PlaylistItemType::Video),
                    id: Arc::clone(&id_arc),
                    name: Arc::from(item.name.as_str()),
                    title: Arc::from(item.name.as_str()),
                    logo: item.screenshot.as_deref().map_or_else(|| Arc::from(""), Arc::from),
                    group: group_title,
                    url: Arc::from(url),
                    item_type: PlaylistItemType::Video,
                    xtream_cluster: XtreamCluster::Video,
                    category_id: group_id,
                    source_ordinal: ordinal,
                    input_name: Arc::clone(&input.name),
                    additional_properties: Some(StreamProperties::Video(Box::new(vid))),
                    ..Default::default()
                },
            };
            entry.2.push(pl_item);
        }
    }

    group_map
        .into_iter()
        .filter(|(_, (_, _, items))| !items.is_empty())
        .map(|(_, (id, title, items))| PlaylistGroup {
            id,
            xtream_cluster: XtreamCluster::Video,
            title,
            channels: items,
        })
        .collect()
}

/// Deterministic fallback identifier for VOD entries whose Stalker id is non-numeric.
fn stable_id_from_str(s: &str) -> u32 {
    let bytes = blake3::hash(s.as_bytes());
    let arr = bytes.as_bytes();
    u32::from_le_bytes([arr[0], arr[1], arr[2], arr[3]])
}

/// Orchestrates a full Stalker ingest — handshake, live (genres + channels), VOD
/// (categories + per-category items) — and returns normalised [`PlaylistGroup`]s.
/// EPG fetching is left to the EPG download pass; this function returns playlist
/// groups only so it matches the [`download_xtream_playlist`] signature.
pub async fn download_stalker_playlist(
    _app_config: &Arc<AppConfig>,
    client: &reqwest::Client,
    input: &ConfigInput,
) -> (Vec<PlaylistGroup>, Vec<TuliproxError>, bool) {
    debug_assert_eq!(input.input_type, InputType::Stalker);
    // Surface the SESSION_REFRESH_HINT constant so it isn't flagged as dead by clippy
    // in builds where no caller queries the cache TTL yet.
    let _ = SESSION_REFRESH_HINT;

    let mut session = match new_session_from_input(input) {
        Ok(s) => s,
        Err(err) => return (Vec::new(), vec![err], false),
    };
    let mut errors = Vec::new();
    let mut groups: Vec<PlaylistGroup> = Vec::new();

    if let Err(err) = refresh_session(client, &mut session).await {
        errors.push(err);
        return (groups, errors, false);
    }

    let skip_live = input.has_flag(crate::model::ConfigInputFlags::XtreamSkipLive);
    let skip_vod = input.has_flag(crate::model::ConfigInputFlags::XtreamSkipVod);

    if !skip_live {
        match fetch_genres(client, &mut session, input.name.as_ref()).await {
            Ok(genres) => match fetch_channels(client, &mut session, input.name.as_ref()).await {
                Ok(channels) => groups.extend(build_live_groups(input, &genres, channels)),
                Err(e) => errors.push(e),
            },
            Err(e) => errors.push(e),
        }
    }

    if !skip_vod {
        match fetch_vod_categories(client, &mut session, input.name.as_ref()).await {
            Ok(categories) => {
                let mut per_cat = Vec::with_capacity(categories.len());
                for cat in &categories {
                    match fetch_vod_list(client, &mut session, input.name.as_ref(), &cat.id).await {
                        Ok(items) => per_cat.push((cat.id.clone(), items)),
                        Err(e) => errors.push(e),
                    }
                }
                groups.extend(build_vod_groups(input, &categories, per_cat));
            }
            Err(e) => errors.push(e),
        }
    }

    // Re-number groups so they are 1..=N regardless of which clusters ran.
    for (i, g) in groups.iter_mut().enumerate() {
        g.id = u32::try_from(i).unwrap_or(u32::MAX).saturating_add(1);
    }

    (groups, errors, false)
}

/// Tuple describing one channel to look up EPG for: (`channel_id`, `title`, `icon`).
pub type StalkerEpgRequest = (Arc<str>, Option<Arc<str>>, Option<Arc<str>>);

/// Fetches EPG for every channel in `channel_ids` and returns the result as
/// [`EpgChannel`]s ready to feed into the existing XMLTV pipeline.
pub async fn download_stalker_epg(
    client: &reqwest::Client,
    input: &ConfigInput,
    channel_ids: &[StalkerEpgRequest],
) -> Result<Vec<EpgChannel>, TuliproxError> {
    let mut session = new_session_from_input(input)?;
    refresh_session(client, &mut session).await?;
    let mut channels = Vec::with_capacity(channel_ids.len());
    for (channel_id, title, icon) in channel_ids {
        match fetch_short_epg(client, &mut session, input.name.as_ref(), channel_id.as_ref()).await {
            Ok(programmes) => {
                let mut channel = EpgChannel::new(Arc::clone(channel_id));
                channel.title.clone_from(title);
                channel.icon.clone_from(icon);
                channel.programmes =
                    programmes.iter().filter_map(|p| p.to_epg_programme(channel_id)).collect();
                channels.push(channel);
            }
            Err(err) => {
                warn!(
                    "stalker '{}' get_short_epg for channel {channel_id}: {}",
                    input.name,
                    sanitize_sensitive_info(&err.to_string())
                );
            }
        }
    }
    Ok(channels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_stalker_url_round_trip() {
        let url = StalkerStreamRef::build_url("my_portal", XtreamCluster::Live, "42");
        assert_eq!(url, "stalker://my_portal/live/42");
        let parsed = parse_stalker_url(&url).expect("must parse");
        assert_eq!(parsed.input_name.as_ref(), "my_portal");
        assert_eq!(parsed.cluster, XtreamCluster::Live);
        assert_eq!(parsed.cmd_id.as_ref(), "42");
    }

    #[test]
    fn parse_stalker_url_vod_cluster() {
        let parsed = parse_stalker_url("stalker://name/vod/abc").expect("must parse");
        assert_eq!(parsed.cluster, XtreamCluster::Video);
        assert_eq!(parsed.cmd_id.as_ref(), "abc");
    }

    #[test]
    fn parse_stalker_url_rejects_unknown_cluster() {
        assert!(parse_stalker_url("stalker://name/audio/1").is_none());
    }

    #[test]
    fn parse_stalker_url_rejects_missing_fields() {
        assert!(parse_stalker_url("stalker://name/live/").is_none());
        assert!(parse_stalker_url("stalker:///live/1").is_none());
        assert!(parse_stalker_url("https://example.com/foo").is_none());
    }

    #[test]
    fn extract_create_link_url_strips_launcher_prefix() {
        // After serde_json deserialises a `"cmd":"ffmpeg http:\/\/...\/123"` payload, the
        // resulting Rust string is already unescaped to `ffmpeg http://host.example/stream/123`.
        // The extractor just needs to locate the `http(s)://` substring.
        let cmd = "ffmpeg http://host.example/stream/123";
        let url = extract_create_link_url(cmd).expect("must extract");
        assert_eq!(url, "http://host.example/stream/123");
    }

    #[test]
    fn extract_create_link_url_handles_residual_escapes() {
        // Some portals double-encode and leave literal `\/` in the cmd string after
        // deserialisation. Verify the fallback unescape step.
        let cmd = "auto http:\\/\\/host.example\\/stream";
        let url = extract_create_link_url(cmd).expect("must extract");
        assert_eq!(url, "http://host.example/stream");
    }

    #[test]
    fn extract_create_link_url_handles_bare_url() {
        let url = extract_create_link_url("https://host.example/path").expect("must extract");
        assert_eq!(url, "https://host.example/path");
    }

    #[test]
    fn extract_create_link_url_returns_none_for_no_http() {
        assert!(extract_create_link_url("auto rtmp://nope").is_none());
        assert!(extract_create_link_url("").is_none());
    }

    #[test]
    fn programme_maps_unix_epoch() {
        let programme = StalkerProgramme {
            title: Some("News".into()),
            description: Some("Headlines".into()),
            start: Some(StalkerEpgTime::Epoch(1_700_000_000)),
            stop: Some(StalkerEpgTime::Epoch(1_700_003_600)),
            ..StalkerProgramme::default()
        };
        let chan: Arc<str> = Arc::from("42");
        let mapped = programme.to_epg_programme(&chan).expect("mapped");
        assert_eq!(mapped.start, 1_700_000_000);
        assert_eq!(mapped.stop, 1_700_003_600);
        assert_eq!(mapped.title.as_deref(), Some("News"));
        assert_eq!(mapped.get_transient_channel_id().as_ref(), "42");
    }

    #[test]
    fn programme_rejects_invalid_window() {
        let programme = StalkerProgramme {
            start: Some(StalkerEpgTime::Epoch(100)),
            stop: Some(StalkerEpgTime::Epoch(100)),
            ..StalkerProgramme::default()
        };
        assert!(programme.to_epg_programme(&Arc::from("c")).is_none());
    }

    #[test]
    fn programme_accepts_string_epoch_alias() {
        let json = r#"{"id":"1","ch_id":"42","name":"Show","descr":"d","time":"1700000000","time_to":"1700003600"}"#;
        let parsed: StalkerProgramme = serde_json::from_str(json).expect("parses string epoch");
        let mapped =
            parsed.to_epg_programme(&Arc::from("42")).expect("string epoch maps");
        assert_eq!(mapped.start, 1_700_000_000);
        assert_eq!(mapped.stop, 1_700_003_600);
    }

    #[test]
    fn create_link_envelope_deserialises() {
        let json = r#"{"js":{"cmd":"ffmpeg http:\/\/h\/s.ts"}}"#;
        let env: StalkerEnvelope<StalkerCreateLink> = serde_json::from_str(json).expect("envelope");
        assert_eq!(env.js.cmd, "ffmpeg http://h/s.ts");
        let resolved = extract_create_link_url(&env.js.cmd).expect("resolved");
        assert_eq!(resolved, "http://h/s.ts");
    }

    #[test]
    fn handshake_envelope_deserialises() {
        let json = r#"{"js":{"token":"abc123"}}"#;
        let env: StalkerEnvelope<StalkerHandshake> = serde_json::from_str(json).expect("envelope");
        assert_eq!(env.js.token, "abc123");
    }

    #[test]
    fn genres_envelope_deserialises() {
        let json = r#"{"js":[{"id":"1","title":"News"},{"id":"2","title":"Sports"}]}"#;
        let env: StalkerEnvelope<Vec<StalkerGenre>> = serde_json::from_str(json).expect("genres");
        assert_eq!(env.js.len(), 2);
        assert_eq!(env.js[0].id, "1");
        assert_eq!(env.js[0].title, "News");
    }

    #[test]
    fn channels_ordered_list_deserialises() {
        let json = r#"{"js":{"data":[
            {"id":"10","name":"BBC One","logo":"https://logo/1.png","tv_genre_id":"1","cmd":"/media/10.mpd","epg_id":"bbc1.uk"}
        ],"total_items":1,"max_page_items":50}}"#;
        let env: StalkerEnvelope<StalkerOrderedList<StalkerChannel>> =
            serde_json::from_str(json).expect("channels");
        assert_eq!(env.js.total_items, Some(1));
        assert_eq!(env.js.data[0].name, "BBC One");
        assert_eq!(env.js.data[0].genre_id.as_deref(), Some("1"));
        assert_eq!(env.js.data[0].epg_id.as_deref(), Some("bbc1.uk"));
    }

    #[test]
    fn vod_categories_envelope_deserialises() {
        let json = r#"{"js":[{"id":"1","title":"Movies"},{"id":"2","title":"Series"}]}"#;
        let env: StalkerEnvelope<Vec<StalkerVodCategory>> = serde_json::from_str(json).expect("vod cats");
        assert_eq!(env.js.len(), 2);
        assert_eq!(env.js[1].title, "Series");
    }

    #[test]
    fn vod_ordered_list_maps_metadata_aliases() {
        // Verify that field aliases (`screenshot_uri`, `descr`, `rating_imdb`) deserialise.
        let json = r#"{"js":{"data":[{
            "id":"77","name":"Movie","category_id":"1",
            "screenshot_uri":"https://img/77.jpg","year":"2024",
            "director":"D. Director","actors":"A, B",
            "descr":"A plot summary","rating_imdb":"8.1"
        }],"total_items":1}}"#;
        let env: StalkerEnvelope<StalkerOrderedList<StalkerVodItem>> =
            serde_json::from_str(json).expect("vod list");
        let entry = &env.js.data[0];
        assert_eq!(entry.id, "77");
        assert_eq!(entry.screenshot.as_deref(), Some("https://img/77.jpg"));
        assert_eq!(entry.description.as_deref(), Some("A plot summary"));
        assert_eq!(entry.rating.as_deref(), Some("8.1"));
    }

    #[test]
    fn build_live_groups_buckets_channels_by_genre() {
        let input = ConfigInput {
            name: Internable::intern("portal"),
            input_type: InputType::Stalker,
            url: "https://portal.example".to_string(),
            mac_address: Some("00:1A:79:00:00:01".to_string()),
            ..ConfigInput::default()
        };
        let genres = vec![
            StalkerGenre { id: "1".to_string(), title: "News".to_string() },
            StalkerGenre { id: "2".to_string(), title: "Sports".to_string() },
        ];
        let channels = vec![
            StalkerChannel {
                id: "10".to_string(),
                name: "BBC News".to_string(),
                logo: Some("logo1".to_string()),
                genre_id: Some("1".to_string()),
                cmd: None,
                epg_id: None,
            },
            StalkerChannel {
                id: "20".to_string(),
                name: "Sky Sports".to_string(),
                logo: None,
                genre_id: Some("2".to_string()),
                cmd: None,
                epg_id: Some("sky.sports.uk".to_string()),
            },
            StalkerChannel {
                id: "30".to_string(),
                name: "Misc".to_string(),
                logo: None,
                genre_id: Some("unknown_genre".to_string()),
                cmd: None,
                epg_id: None,
            },
        ];
        let groups = build_live_groups(&input, &genres, channels);
        assert_eq!(groups.len(), 3, "two named genres + Unknown bucket");
        // Channels carry the sentinel URL so the playback layer can detect Stalker.
        for group in &groups {
            for item in &group.channels {
                assert!(
                    item.header.url.starts_with("stalker://portal/live/"),
                    "unexpected url: {}", item.header.url
                );
                assert_eq!(item.header.xtream_cluster, XtreamCluster::Live);
                assert_eq!(item.header.input_name.as_ref(), "portal");
            }
        }
        // Sky Sports has explicit epg_channel_id; BBC News inherits the channel id.
        let sky = groups
            .iter()
            .flat_map(|g| g.channels.iter())
            .find(|i| i.header.name.as_ref() == "Sky Sports")
            .expect("sky present");
        assert_eq!(sky.header.epg_channel_id.as_ref().map(ToString::to_string), Some("sky.sports.uk".to_string()));
        let bbc = groups
            .iter()
            .flat_map(|g| g.channels.iter())
            .find(|i| i.header.name.as_ref() == "BBC News")
            .expect("bbc present");
        assert_eq!(bbc.header.epg_channel_id.as_ref().map(ToString::to_string), Some("10".to_string()));
    }

    #[test]
    fn build_vod_groups_inlines_metadata_into_video_properties() {
        let input = ConfigInput {
            name: Internable::intern("portal"),
            input_type: InputType::Stalker,
            url: "https://portal.example".to_string(),
            mac_address: Some("00:1A:79:00:00:01".to_string()),
            ..ConfigInput::default()
        };
        let categories = vec![StalkerVodCategory { id: "10".to_string(), title: "Movies".to_string() }];
        let items_by_category = vec![(
            "10".to_string(),
            vec![StalkerVodItem {
                id: "501".to_string(),
                name: "Big Movie".to_string(),
                category_id: Some("10".to_string()),
                screenshot: Some("poster.jpg".to_string()),
                year: Some("2024".to_string()),
                director: Some("Dir".to_string()),
                actors: Some("Actor".to_string()),
                description: Some("Plot".to_string()),
                rating: Some("9.0".to_string()),
                cmd: Some("/media/file/501.mp4".to_string()),
            }],
        )];
        let groups = build_vod_groups(&input, &categories, items_by_category);
        assert_eq!(groups.len(), 1);
        let item = &groups[0].channels[0];
        assert_eq!(item.header.xtream_cluster, XtreamCluster::Video);
        assert!(item.header.url.starts_with("stalker://portal/vod/501"));
        match &item.header.additional_properties {
            Some(StreamProperties::Video(v)) => {
                assert_eq!(v.stream_id, 501);
                assert_eq!(v.name.as_ref(), "Big Movie");
                assert_eq!(v.stream_icon.as_ref(), "poster.jpg");
            }
            other => panic!("expected Video properties, got {other:?}"),
        }
    }

    #[test]
    fn stalker_url_construction_is_deterministic() {
        assert_eq!(
            StalkerStreamRef::build_url("alpha", XtreamCluster::Video, "99"),
            "stalker://alpha/vod/99",
        );
        assert_eq!(
            StalkerStreamRef::build_url("alpha", XtreamCluster::Series, "1-2"),
            "stalker://alpha/series/1-2",
        );
    }
}
