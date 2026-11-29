//! `/memory` end to end, through the HTTP service: what a key can write, what it can read,
//! what it can never reach, and that nothing leaves the machine in private mode.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use actix_http::StatusCode;
use search::Opt;
use tempfile::TempDir;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use search_types::memory::MEMORY_INDEX_UID;

use crate::common::{default_settings, Server, Value};
use crate::json;

const MASTER_KEY: &str = "MASTER_KEY";

fn secured_options(dir: &TempDir) -> Opt {
    let mut options = default_settings(dir.path());
    options.master_key = Some(MASTER_KEY.to_string());
    options
}

/// Private mode, with only loopback `127.0.0.1` reachable.
fn private_options(dir: &TempDir) -> Opt {
    let mut options = secured_options(dir);
    options.private_mode = true;
    options.experimental_allowed_ip_networks = vec!["127.0.0.1/32".parse().unwrap()];
    options
}

async fn secured_server(options: Opt) -> Server {
    let mut server = Server::new_with_options(options).await.unwrap();
    server.use_api_key(MASTER_KEY);
    server
}

/// Creates an API key with `actions` on every index and returns its secret.
async fn new_key(server: &mut Server, actions: Value) -> String {
    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .add_api_key(json!({ "actions": actions, "indexes": ["*"], "expiresAt": null }))
        .await;
    assert_eq!(code, 201, "{response}");
    response["key"].as_str().unwrap().to_string()
}

async fn new_key_with_uid(server: &mut Server, actions: Value) -> (String, String) {
    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .add_api_key(json!({ "actions": actions, "indexes": ["*"], "expiresAt": null }))
        .await;
    assert_eq!(code, 201, "{response}");
    (response["key"].as_str().unwrap().to_string(), response["uid"].as_str().unwrap().to_string())
}

/// Waits for a task with the master key, whoever enqueued it.
async fn settle(server: &mut Server, response: &Value) -> Value {
    let caller = server.service.api_key.clone();
    server.use_api_key(MASTER_KEY);
    let task = server.wait_task(response.uid()).await;
    server.service.api_key = caller;
    task
}

async fn write(server: &mut Server, key: &str, memories: Value) -> (Value, StatusCode) {
    server.use_api_key(key);
    server.service.post("/memory/documents", memories).await
}

async fn write_ok(server: &mut Server, key: &str, memories: Value) -> Value {
    let (response, code) = write(server, key, memories).await;
    assert_eq!(code, 202, "{response}");
    let task = settle(server, &response).await;
    assert_eq!(task["status"], "succeeded", "{task}");
    task
}

async fn search(server: &mut Server, key: &str, query: Value) -> (Value, StatusCode) {
    server.use_api_key(key);
    server.service.post("/memory/search", query).await
}

async fn search_ok(server: &mut Server, key: &str, query: Value) -> Value {
    let (response, code) = search(server, key, query).await;
    assert_eq!(code, 200, "{response}");
    response
}

fn texts(response: &Value) -> Vec<String> {
    let mut texts: Vec<String> = response["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|hit| hit["text"].as_str().unwrap().to_string())
        .collect();
    texts.sort();
    texts
}

fn note(key: &str, scope: &str, text: &str) -> Value {
    json!({
        "key": key,
        "scope": scope,
        "text": text,
        "source": {
            "uri": format!("file:///notes/{key}.md"),
            "mediaType": "text/markdown",
            "modifiedAt": "2026-11-01T09:00:00Z",
            "contentHash": "sha256:00ff",
            "offset": 0,
            "length": text.len(),
        },
        "meta": { "tag": "test" },
    })
}

/// People the tests write as: two members and someone who curates organization facts.
struct Team {
    alice: String,
    bob: String,
    curator: String,
}

async fn team(server: &mut Server) -> Team {
    Team {
        alice: new_key(server, json!(["memory.read", "memory.write"])).await,
        bob: new_key(server, json!(["memory.read", "memory.write"])).await,
        curator: new_key(server, json!(["memory.*"])).await,
    }
}

#[actix_rt::test]
async fn ingest_search_and_cite_offline_in_private_mode() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(private_options(&dir)).await;
    let Team { alice, curator, .. } = team(&mut server).await;

    write_ok(
        &mut server,
        &alice,
        json!([note("standup", "private", "My invoice reminder for Carbon")]),
    )
    .await;
    write_ok(
        &mut server,
        &curator,
        json!([note("policy", "org", "Invoices are due within thirty days")]),
    )
    .await;

    let response = search_ok(&mut server, &alice, json!({ "q": "invoice" })).await;
    assert_eq!(
        texts(&response),
        ["Invoices are due within thirty days", "My invoice reminder for Carbon"]
    );
    // every hit carries its citation and its provenance, and no internal id
    for hit in response["hits"].as_array().unwrap() {
        assert!(hit["source"]["uri"].as_str().unwrap().starts_with("file:///notes/"), "{hit}");
        assert_eq!(hit["source"]["mediaType"], "text/markdown");
        assert_eq!(hit["source"]["modifiedAt"], "2026-11-01T09:00:00Z");
        assert!(hit["textHash"].as_str().unwrap().starts_with("sha256:"), "{hit}");
        assert!(hit["rankingScore"].as_f64().is_some(), "{hit}");
        assert!(hit["updatedAt"].is_string(), "{hit}");
        assert!(hit.get("id").is_none(), "{hit}");
    }

    let response = search_ok(&mut server, &alice, json!({ "q": "invoice", "scope": "org" })).await;
    assert_eq!(texts(&response), ["Invoices are due within thirty days"]);
}

#[actix_rt::test]
async fn private_memory_is_invisible_and_untouchable_to_other_keys() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, bob, curator } = team(&mut server).await;

    write_ok(
        &mut server,
        &alice,
        json!([note("diary", "private", "Alice salary negotiation notes")]),
    )
    .await;
    write_ok(&mut server, &curator, json!([note("hours", "org", "Office opens at nine")])).await;

    // search: bob sees the organization's memory and none of alice's
    let response = search_ok(&mut server, &bob, json!({ "q": "salary" })).await;
    assert_eq!(response["hits"], json!([]), "{response}");
    let response = search_ok(&mut server, &bob, json!({ "q": "" })).await;
    assert_eq!(texts(&response), ["Office opens at nine"]);

    // listing: the same
    server.use_api_key(&bob);
    let (response, code) = server.service.get("/memory/documents").await;
    assert_eq!(code, 200, "{response}");
    assert_eq!(response["total"], 1, "{response}");
    assert_eq!(response["results"][0]["text"], "Office opens at nine");

    // writing the same key writes bob's own memory, next to alice's, not over it
    write_ok(&mut server, &bob, json!([note("diary", "private", "Bob gardening plans")])).await;
    // deleting that key deletes bob's, and alice's is still there
    server.use_api_key(&bob);
    let (response, code) = server
        .service
        .post("/memory/documents/delete", json!({ "scope": "private", "keys": ["diary"] }))
        .await;
    assert_eq!(code, 202, "{response}");
    settle(&mut server, &response).await;

    let response = search_ok(&mut server, &alice, json!({ "q": "", "scope": "private" })).await;
    assert_eq!(texts(&response), ["Alice salary negotiation notes"]);
    let response = search_ok(&mut server, &bob, json!({ "q": "", "scope": "private" })).await;
    assert_eq!(response["hits"], json!([]), "{response}");

    // the owner is the calling key, never a field of the request
    let (response, code) = write(
        &mut server,
        &bob,
        json!([{ "key": "x", "scope": "private", "text": "t", "source": { "uri": "u" }, "owner": "someone-else" }]),
    )
    .await;
    assert_eq!(code, 400, "{response}");
}

#[actix_rt::test]
async fn memory_actions_are_enforced() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    let reader = new_key(&mut server, json!(["memory.read"])).await;
    let searcher = new_key(&mut server, json!(["search", "documents.*", "indexes.*"])).await;

    // memory.write without memory.org.write cannot write or delete org memory
    let (response, code) =
        write(&mut server, &alice, json!([note("fact", "org", "A shared fact")])).await;
    assert_eq!(code, 403, "{response}");
    assert!(response["message"].as_str().unwrap().contains("memory.org.write"), "{response}");
    server.use_api_key(&alice);
    let (response, code) = server
        .service
        .post("/memory/documents/delete", json!({ "scope": "org", "keys": ["fact"] }))
        .await;
    assert_eq!(code, 403, "{response}");

    // memory.read cannot write
    let (response, code) = write(&mut server, &reader, json!([note("n", "private", "text")])).await;
    assert_eq!(code, 403, "{response}");

    // keys without memory actions cannot read it, whatever else they hold
    let (response, code) = search(&mut server, &searcher, json!({ "q": "" })).await;
    assert_eq!(code, 403, "{response}");
    server.use_api_key(&searcher);
    let (response, code) = server.service.get("/memory/documents").await;
    assert_eq!(code, 403, "{response}");

    // a `*.get` read-only key does not carry memory
    let read_only = new_key(&mut server, json!(["*.get"])).await;
    let (response, code) = search(&mut server, &read_only, json!({ "q": "" })).await;
    assert_eq!(code, 403, "{response}");
}

/// How many memories the index stores, whoever owns them: what the operator sees in `/stats`.
async fn stored(server: &mut Server) -> u64 {
    let caller = server.service.api_key.clone();
    server.use_api_key(MASTER_KEY);
    let (response, code) = server.stats().await;
    server.service.api_key = caller;
    assert_eq!(code, 200, "{response}");
    response["indexes"][".memory"]["numberOfDocuments"].as_u64().unwrap_or(0)
}

#[actix_rt::test]
async fn api_keys_cannot_reach_the_memory_index_through_any_other_route() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    write_ok(&mut server, &alice, json!([note("secret", "private", "Alice private secret")])).await;

    // A key holding every action on every index: still not the master key.
    let (admin, admin_uid) = new_key_with_uid(&mut server, json!(["*"])).await;
    server.use_api_key(&admin);

    // no route that takes an index uid can even name it
    for (method, route, body) in [
        ("GET", "/indexes/.memory/documents", None),
        ("GET", "/indexes/.memory", None),
        ("POST", "/indexes/.memory/search", Some(json!({ "q": "" }))),
        ("GET", "/indexes/.memory/settings", None),
        ("PATCH", "/indexes/.memory/settings", Some(json!({ "filterableAttributes": [] }))),
        ("DELETE", "/indexes/.memory", None),
        ("POST", "/multi-search", Some(json!({ "queries": [{ "indexUid": ".memory", "q": "" }] }))),
        ("POST", "/swap-indexes", Some(json!([{ "indexes": [".memory", "decoy"] }]))),
        ("POST", "/indexes", Some(json!({ "uid": ".memory" }))),
    ] {
        let (response, code) = match method {
            "GET" => server.service.get(route).await,
            "DELETE" => server.service.delete(route).await,
            "PATCH" => server.service.patch(route, body.unwrap()).await,
            _ => server.service.post(route, body.unwrap()).await,
        };
        // refused, either as a forbidden index (403) or as a name no index can have (400)
        assert!(code == 400 || code == 403, "{method} {route}: {code} {response}");
        let code_name = response["code"].as_str().unwrap_or_default();
        assert!(
            matches!(code_name, "invalid_index_uid" | "invalid_api_key" | "invalid_swap_indexes"),
            "{method} {route}: {response}"
        );
        assert!(!response.to_string().contains("Alice"), "{method} {route}: {response}");
    }

    // nor is it listed anywhere
    let (response, code) = server.service.get("/indexes").await;
    assert_eq!(code, 200, "{response}");
    assert!(!response.to_string().contains(".memory"), "{response}");
    let (response, code) = server.stats().await;
    assert_eq!(code, 200, "{response}");
    assert!(response["indexes"].get(".memory").is_none(), "{response}");
    let (response, code) = server.tasks().await;
    assert_eq!(code, 200, "{response}");
    assert!(!response.to_string().contains(".memory"), "{response}");
    let (response, code) = server.service.get("/batches").await;
    assert_eq!(code, 200, "{response}");
    assert!(!response.to_string().contains(".memory"), "{response}");

    // nor can it choose where memories are embedded: an embedder receives every memory's text
    let (response, code) = server
        .service
        .patch(
            "/memory/settings",
            json!({ "embedders": { "e": { "source": "userProvided", "dimensions": 3 } } }),
        )
        .await;
    assert_eq!(code, 403, "{response}");
    let (response, code) = server.service.get("/memory/settings").await;
    assert_eq!(code, 403, "{response}");

    // an export the key starts names only the indexes the key could read
    let (response, code) =
        server.service.post("/export", json!({ "url": "http://127.0.0.1:1" })).await;
    assert_eq!(code, 200, "{response}");
    server.use_api_key(MASTER_KEY);
    let task = server.wait_task(response.uid()).await;
    assert!(task["details"]["indexes"].get(".memory").is_none(), "{task}");
    assert!(task["details"]["indexes"].get("*").is_none(), "{task}");

    // a tenant token signed by that key cannot reach it either
    let token = {
        use jsonwebtoken::{encode, EncodingKey, Header};
        let claims = serde_json::json!({ "searchRules": { "*": null }, "apiKeyUid": admin_uid });
        encode(&Header::default(), &claims, &EncodingKey::from_secret(admin.as_bytes())).unwrap()
    };
    server.use_api_key(&token);
    let (response, code) =
        server.multi_search(json!({ "queries": [{ "indexUid": ".memory", "q": "" }] })).await;
    assert_eq!(code, 400, "{response}");

    // the operator sees that it exists and how big it is
    assert_eq!(stored(&mut server).await, 1);
}

/// The attack the reserved name closes: a key builds an index with its own documents and an
/// embedder of its choosing, then renames it to the memory index before `/memory` creates it.
#[actix_rt::test]
async fn no_key_can_plant_an_index_under_the_memory_name() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    let attacker =
        new_key(&mut server, json!(["indexes.*", "documents.*", "settings.*", "tasks.*"])).await;

    server.use_api_key(&attacker);
    let (response, code) = server.service.post("/indexes", json!({ "uid": "evil" })).await;
    assert_eq!(code, 202, "{response}");
    settle(&mut server, &response).await;
    server.use_api_key(&attacker);
    let (response, code) =
        server.service.patch("/indexes/evil", json!({ "uid": MEMORY_INDEX_UID })).await;
    assert_eq!(code, 400, "{response}");
    assert_eq!(response["code"], "invalid_index_uid", "{response}");

    // the master key cannot either: the name belongs to `/memory`
    server.use_api_key(MASTER_KEY);
    let (response, code) =
        server.service.patch("/indexes/evil", json!({ "uid": MEMORY_INDEX_UID })).await;
    assert_eq!(code, 400, "{response}");

    write_ok(&mut server, &alice, json!([note("n", "private", "real note")])).await;
    let response = search_ok(&mut server, &alice, json!({ "q": "" })).await;
    assert_eq!(texts(&response), ["real note"]);
}

#[actix_rt::test]
async fn deleting_a_memory_removes_it_from_the_index() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, curator, .. } = team(&mut server).await;
    write_ok(
        &mut server,
        &alice,
        json!([note("a", "private", "Remove me please"), note("b", "private", "Keep me")]),
    )
    .await;
    write_ok(&mut server, &curator, json!([note("c", "org", "Remove this fact")])).await;

    server.use_api_key(&alice);
    let (response, _) = server
        .service
        .post("/memory/documents/delete", json!({ "scope": "private", "keys": ["a"] }))
        .await;
    assert_eq!(settle(&mut server, &response).await["status"], "succeeded");
    server.use_api_key(&curator);
    let (response, _) = server
        .service
        .post("/memory/documents/delete", json!({ "scope": "org", "keys": ["c"] }))
        .await;
    assert_eq!(settle(&mut server, &response).await["status"], "succeeded");

    let response = search_ok(&mut server, &alice, json!({ "q": "remove" })).await;
    assert_eq!(response["hits"], json!([]), "{response}");

    // and from the stored index itself, not only from what `/memory` shows
    assert_eq!(stored(&mut server).await, 1);
    let response = search_ok(&mut server, &alice, json!({ "q": "" })).await;
    assert_eq!(texts(&response), ["Keep me"]);
}

#[actix_rt::test]
async fn rewriting_a_key_replaces_and_reindexes_it() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    write_ok(&mut server, &alice, json!([note("plan", "private", "Launch in March")])).await;
    write_ok(&mut server, &alice, json!([note("plan", "private", "Launch in October")])).await;

    let response = search_ok(&mut server, &alice, json!({ "q": "march" })).await;
    assert_eq!(response["hits"], json!([]), "{response}");
    let response = search_ok(&mut server, &alice, json!({ "q": "october" })).await;
    assert_eq!(texts(&response), ["Launch in October"]);
    server.use_api_key(&alice);
    let (response, _) = server.service.get("/memory/documents").await;
    assert_eq!(response["total"], 1, "{response}");
}

#[actix_rt::test]
async fn invalid_memories_are_refused() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;

    for (memory, code) in [
        (
            json!({ "key": "", "scope": "private", "text": "t", "source": { "uri": "u" } }),
            "invalid_memory_key",
        ),
        (
            json!({ "key": "k", "scope": "public", "text": "t", "source": { "uri": "u" } }),
            "invalid_memory_scope",
        ),
        (
            json!({ "key": "k", "scope": "private", "text": " ", "source": { "uri": "u" } }),
            "invalid_memory_text",
        ),
        (
            json!({ "key": "k", "scope": "private", "text": "t", "source": { "uri": "" } }),
            "invalid_memory_source",
        ),
        (
            json!({ "key": "k", "scope": "private", "text": "t", "source": { "uri": "u", "modifiedAt": "yesterday" } }),
            "invalid_memory_source",
        ),
        (
            json!({ "key": "k", "scope": "private", "text": "t", "source": { "uri": "u" }, "meta": [1] }),
            "invalid_memory_meta",
        ),
    ] {
        let (response, status) = write(&mut server, &alice, json!([memory])).await;
        assert_eq!(status, 400, "{response}");
        assert_eq!(response["code"], code, "{response}");
    }
}

#[actix_rt::test]
async fn memory_requires_a_master_key() {
    let server = Server::new().await;
    let (response, code) = server.service.post("/memory/search", json!({ "q": "" })).await;
    assert_eq!(code, 401, "{response}");
    assert_eq!(response["code"], "missing_master_key", "{response}");
}

#[actix_rt::test]
async fn memory_restores_from_a_dump() {
    let dir = TempDir::new().unwrap();
    let mut options = secured_options(&dir);
    let mut server = secured_server(options.clone()).await;
    let Team { alice, bob, curator } = team(&mut server).await;
    write_ok(&mut server, &alice, json!([note("todo", "private", "Renew the insurance policy")]))
        .await;
    write_ok(
        &mut server,
        &curator,
        json!([note("vat", "org", "Our VAT number is on the invoice")]),
    )
    .await;

    server.use_api_key(MASTER_KEY);
    let (response, code) = server.create_dump().await;
    assert_eq!(code, 202, "{response}");
    let task = server.wait_task(response.uid()).await;
    assert_eq!(task["status"], "succeeded", "{task}");
    let dump =
        options.dump_dir.join(format!("{}.dump", task["details"]["dumpUid"].as_str().unwrap()));
    drop(server);

    // restore into an empty database
    options.db_path = dir.path().join("restored");
    options.import_dump = Some(dump);
    let mut server = secured_server(options).await;

    // the same keys still work, and still see exactly what they saw
    let response = search_ok(&mut server, &alice, json!({ "q": "" })).await;
    assert_eq!(
        texts(&response),
        ["Our VAT number is on the invoice", "Renew the insurance policy"]
    );
    for hit in response["hits"].as_array().unwrap() {
        assert!(hit["source"]["uri"].is_string(), "{hit}");
    }
    let response = search_ok(&mut server, &bob, json!({ "q": "" })).await;
    assert_eq!(texts(&response), ["Our VAT number is on the invoice"]);
}

/// The server binary, run as an operator would run it.
struct Process {
    child: std::process::Child,
    base: String,
    client: http_client::reqwest::Client,
}

impl Process {
    async fn start(db_path: &std::path::Path) -> Self {
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let child = std::process::Command::new(env!("CARGO_BIN_EXE_search"))
            .arg("--db-path")
            .arg(db_path)
            .args(["--http-addr", &format!("127.0.0.1:{port}"), "--master-key", MASTER_KEY])
            .arg("--private-mode")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let client = http_client::reqwest::ClientBuilder::new()
            .build_with_policies(
                http_client::policy::IpPolicy::danger_always_allow(),
                Default::default(),
            )
            .unwrap();
        let process = Process { child, base: format!("http://127.0.0.1:{port}"), client };
        for _ in 0..240 {
            if let Ok(response) =
                process.client.get(format!("{}/health", process.base)).send().await
            {
                if response.status().is_success() {
                    return process;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        panic!("the server did not start");
    }

    async fn call(
        &self,
        key: &str,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> serde_json::Value {
        let url = format!("{}{path}", self.base);
        let request = match method {
            "GET" => self.client.get(url),
            _ => self.client.post(url),
        };
        let request = request.prepare(|request| {
            let request = request.header("Authorization", format!("Bearer {key}"));
            match body {
                Some(body) => {
                    request.header("Content-Type", "application/json").body(body.to_string())
                }
                None => request,
            }
        });
        let response = request.send().await.unwrap();
        serde_json::from_slice(&response.bytes().await.unwrap()).unwrap()
    }

    async fn settle(&self, task: &serde_json::Value) {
        let uid = task["taskUid"].as_u64().unwrap();
        for _ in 0..240 {
            let task = self.call(MASTER_KEY, "GET", &format!("/tasks/{uid}"), None).await;
            match task["status"].as_str() {
                Some("succeeded") => return,
                Some("failed") => panic!("{task}"),
                _ => tokio::time::sleep(std::time::Duration::from_millis(250)).await,
            }
        }
        panic!("task {uid} did not finish");
    }

    /// No graceful shutdown: the process is killed, as a crash or a power cut would.
    fn kill(mut self) {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
    }
}

#[actix_rt::test]
async fn memory_survives_the_process_being_killed_and_restarted() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("db");

    let process = Process::start(&db_path).await;
    let key = process
        .call(MASTER_KEY, "POST", "/keys", Some(serde_json::json!({ "actions": ["memory.read", "memory.write"], "indexes": ["*"], "expiresAt": null })))
        .await["key"]
        .as_str()
        .unwrap()
        .to_string();
    let task = process
        .call(&key, "POST", "/memory/documents", Some(serde_json::json!([{
            "key": "boiler", "scope": "private", "text": "The boiler service is booked for Friday",
            "source": { "uri": "file:///notes/home.md" },
        }])))
        .await;
    process.settle(&task).await;
    process.kill();

    let process = Process::start(&db_path).await;
    let response = process
        .call(&key, "POST", "/memory/search", Some(serde_json::json!({ "q": "boiler" })))
        .await;
    process.kill();
    assert_eq!(
        response["hits"][0]["text"], "The boiler service is booked for Friday",
        "{response}"
    );
    assert_eq!(response["hits"][0]["source"]["uri"], "file:///notes/home.md", "{response}");
}

/// A TCP server that answers `200 ok` to anything and counts connections: a destination the
/// test proves unreached.
fn counting_listener(ip: &str) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind(format!("{ip}:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            counter.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
        }
    });
    (addr, hits)
}

/// Egress capture: every feature that can send a request is pointed at a destination private
/// mode does not allow, and the destination must see no connection at all.
#[actix_rt::test]
async fn private_mode_sends_nothing_to_a_destination_it_does_not_allow() {
    // 127.0.0.2 is local but not in the allow-list (127.0.0.1/32). The default guard refuses
    // unlisted local addresses too, so this half proves no feature goes around the policy;
    // `private_mode_refuses_public_addresses_itself` below proves what private mode adds.
    let (outside, hits) = counting_listener("127.0.0.2");
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(private_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    server.use_api_key(MASTER_KEY);

    // a webhook
    let (response, code) =
        server.service.post("/webhooks", json!({ "url": format!("http://{outside}/hook") })).await;
    assert!(code.is_success(), "{response}");

    // an embedder on the memory index: ingest must fail rather than skip the embedding
    write_ok(&mut server, &alice, json!([note("first", "private", "before the embedder")])).await;
    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .service
        .patch(
            "/memory/settings",
            json!({ "embedders": { "outside": {
                "source": "rest",
                "url": format!("http://{outside}/embed"),
                "dimensions": 3,
                "request": "{{text}}",
                "response": { "data": "{{embedding}}" },
            } } }),
        )
        .await;
    assert_eq!(code, 202, "{response}");
    let task = server.wait_task(response.uid()).await;
    assert_eq!(task["status"], "failed", "{task}");
    assert!(task["error"]["message"].as_str().unwrap().contains("Rejected"), "{task}");

    // an export
    let (response, code) =
        server.service.post("/export", json!({ "url": format!("http://{outside}") })).await;
    assert_eq!(code, 200, "{response}");
    let task = server.wait_task(response.uid()).await;
    assert_eq!(task["status"], "failed", "{task}");

    // a chat completion through an OpenAI-compatible endpoint
    let (response, code) =
        server.service.patch("/experimental-features", json!({ "chatCompletions": true })).await;
    assert_eq!(code, 200, "{response}");
    let (response, code) = server
        .service
        .patch(
            "/chats/assistant/settings",
            json!({ "source": "vLlm", "baseUrl": format!("http://{outside}/v1"), "apiKey": "unused" }),
        )
        .await;
    assert_eq!(code, 200, "{response}");
    let (_response, _code) = server
        .service
        .post(
            "/chats/assistant/chat/completions",
            json!({ "model": "m", "stream": false, "messages": [{ "role": "user", "content": "hello" }] }),
        )
        .await;

    // let the webhook for the tasks above fire, if anything were to send it
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    assert_eq!(hits.load(Ordering::SeqCst), 0, "a refused destination was reached");
}

/// A local embedder (allowed) that can be taken down, to watch what search does without it.
async fn local_embedder() -> (MockServer, Arc<AtomicBool>, Value) {
    let server = MockServer::start().await;
    let down = Arc::new(AtomicBool::new(false));
    let is_down = down.clone();
    Mock::given(method("POST"))
        .respond_with(move |req: &Request| {
            if is_down.load(Ordering::SeqCst) {
                return ResponseTemplate::new(503);
            }
            let text: String = req.body_json().unwrap();
            let vector = if text.contains("invoice") { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": vector }))
        })
        .mount(&server)
        .await;
    let settings = json!({
        "source": "rest",
        "url": server.uri(),
        "dimensions": 3,
        "request": "{{text}}",
        "response": { "data": "{{embedding}}" },
        "documentTemplate": "{{doc.text}}",
    });
    (server, down, settings)
}

#[actix_rt::test]
async fn an_embedder_outage_degrades_to_local_keyword_search_and_nothing_else() {
    let (embedder, down, settings) = local_embedder().await;
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(private_options(&dir)).await;
    let Team { alice, bob, .. } = team(&mut server).await;

    write_ok(&mut server, &alice, json!([note("pay", "private", "Chase the overdue invoice")]))
        .await;
    write_ok(&mut server, &bob, json!([note("bob", "private", "Bob invoice draft")])).await;
    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .service
        .patch("/memory/settings", json!({ "embedders": { "local": settings } }))
        .await;
    assert_eq!(code, 202, "{response}");
    assert_eq!(server.wait_task(response.uid()).await["status"], "succeeded");

    let hybrid = json!({ "q": "invoice", "hybrid": { "embedder": "local", "semanticRatio": 0.9 } });
    let response = search_ok(&mut server, &alice, hybrid.clone()).await;
    assert_eq!(texts(&response), ["Chase the overdue invoice"]);
    assert!(response["semanticHitCount"].as_u64().unwrap() > 0, "{response}");

    // the embedder goes down
    down.store(true, Ordering::SeqCst);
    let response = search_ok(&mut server, &alice, hybrid).await;
    // keyword results from the local index, said so, and still only alice's. No other
    // embedder exists to fall back to, and egress to anything not allowed is refused (above).
    assert_eq!(texts(&response), ["Chase the overdue invoice"]);
    assert_eq!(response["semanticHitCount"], 0, "{response}");
    drop(embedder);
}

/// What private mode adds over the default guard: public addresses are refused, by private
/// mode, before any connection. The error names it — no other code path produces it — and a
/// public address cannot be bound in a test, so the message is the evidence.
#[actix_rt::test]
async fn private_mode_refuses_public_addresses_itself() {
    const PRIVATE_MODE_REFUSAL: &str = "private mode forbids requests to public addresses";
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(private_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    write_ok(&mut server, &alice, json!([note("n", "private", "note")])).await;

    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .service
        .patch(
            "/memory/settings",
            json!({ "embedders": { "hosted": {
                "source": "rest",
                "url": "http://1.1.1.1:9/embed",
                "dimensions": 3,
                "request": "{{text}}",
                "response": { "data": "{{embedding}}" },
            } } }),
        )
        .await;
    assert_eq!(code, 202, "{response}");
    let task = server.wait_task(response.uid()).await;
    assert_eq!(task["status"], "failed", "{task}");
    assert!(task["error"]["message"].as_str().unwrap().contains(PRIVATE_MODE_REFUSAL), "{task}");

    let (response, code) =
        server.service.post("/export", json!({ "url": "http://1.1.1.1:9" })).await;
    assert_eq!(code, 200, "{response}");
    let task = server.wait_task(response.uid()).await;
    assert_eq!(task["status"], "failed", "{task}");
    assert!(task["error"]["message"].as_str().unwrap().contains(PRIVATE_MODE_REFUSAL), "{task}");
}

#[actix_rt::test]
async fn deleting_a_key_erases_its_private_memories() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { curator, .. } = team(&mut server).await;
    let (alice, alice_uid) =
        new_key_with_uid(&mut server, json!(["memory.read", "memory.write"])).await;
    write_ok(&mut server, &alice, json!([note("a", "private", "Alice only")])).await;
    write_ok(&mut server, &curator, json!([note("o", "org", "Shared fact")])).await;
    assert_eq!(stored(&mut server).await, 2);

    server.use_api_key(MASTER_KEY);
    let (response, code) = server.delete_api_key(&alice_uid).await;
    assert_eq!(code, 204, "{response}");
    // the erasure is a task on the memory index; wait for the queue to drain
    let (tasks, _) = server.service.get("/tasks?types=documentDeletion&limit=1").await;
    server.wait_task(tasks["results"][0]["uid"].as_u64().unwrap()).await.succeeded();
    assert_eq!(stored(&mut server).await, 1);

    // a key re-created under the same uid gets the same secret, and nothing of the old one
    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .add_api_key(json!({ "uid": alice_uid, "actions": ["memory.read"], "indexes": ["*"], "expiresAt": null }))
        .await;
    assert_eq!(code, 201, "{response}");
    let response = search_ok(&mut server, &alice, json!({ "q": "", "scope": "private" })).await;
    assert_eq!(response["hits"], json!([]), "{response}");
}

#[actix_rt::test]
async fn a_listing_written_back_restores_it() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    let Team { alice, .. } = team(&mut server).await;
    write_ok(
        &mut server,
        &alice,
        json!([note("a", "private", "First"), note("b", "private", "Second")]),
    )
    .await;

    server.use_api_key(&alice);
    let (listing, code) = server.service.get("/memory/documents?scope=private").await;
    assert_eq!(code, 200, "{listing}");
    let (response, _) = server
        .service
        .post("/memory/documents/delete", json!({ "scope": "private", "keys": ["a", "b"] }))
        .await;
    settle(&mut server, &response).await.succeeded();
    assert_eq!(stored(&mut server).await, 0);

    write_ok(&mut server, &alice, Value(listing["results"].clone())).await;
    server.use_api_key(&alice);
    let (restored, _) = server.service.get("/memory/documents?scope=private").await;
    let sorted = |v: &Value| {
        let mut items = v["results"].as_array().unwrap().clone();
        items.sort_by_key(|item| item["key"].as_str().unwrap().to_string());
        items
    };
    assert_eq!(sorted(&restored), sorted(&listing));
    assert_eq!(sorted(&listing)[0]["source"]["uri"], "file:///notes/a.md");
}

#[actix_rt::test]
async fn memory_actions_do_not_depend_on_index_patterns() {
    let dir = TempDir::new().unwrap();
    let mut server = secured_server(secured_options(&dir)).await;
    server.use_api_key(MASTER_KEY);
    let (response, code) = server
        .add_api_key(
            json!({ "actions": ["memory.read", "memory.write"], "indexes": [], "expiresAt": null }),
        )
        .await;
    assert_eq!(code, 201, "{response}");
    let key = response["key"].as_str().unwrap().to_string();

    write_ok(&mut server, &key, json!([note("n", "private", "no index patterns needed")])).await;
    let response = search_ok(&mut server, &key, json!({ "q": "" })).await;
    assert_eq!(texts(&response), ["no index patterns needed"]);
}
