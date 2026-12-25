use crate::{
    generate::{AdaptiveLoops, Generation, MODEL_NAME, Message, PrefixCache},
    model::Model,
};
use anyhow::{Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Read;
use tiny_http::{Header, Method, Request, Response, Server};
use tokenizers::Tokenizer;

const MAX_BODY: u64 = 64 * 1024;
const MAX_CONTEXT: usize = 4096;

#[derive(Deserialize)]
struct Chat {
    model: Option<String>,
    messages: Vec<Message>,
    loops: Option<usize>,
    adaptive_loops: Option<AdaptiveLoops>,
    enable_thinking: Option<bool>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    stream: Option<bool>,
    temperature: Option<f32>,
    cache_prompt: Option<bool>,
}

pub fn serve(
    model: &Model<'_>,
    tokenizer: &Tokenizer,
    backend: &str,
    port: u16,
    default_loops: usize,
) -> Result<()> {
    let cache_prompt = match std::env::var("DORY_CACHE_PROMPT").as_deref() {
        Ok("0") => false,
        Ok("1") | Err(std::env::VarError::NotPresent) => true,
        _ => bail!("DORY_CACHE_PROMPT must be 0 or 1"),
    };
    let listener = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("listen: {e}"))?;
    eprintln!(
        "Dory 2.0 on {backend} with {default_loops} default loop(s) listening on http://{}",
        listener.server_addr()
    );
    let mut cache = cache_prompt.then(PrefixCache::default);
    if !cache_prompt {
        eprintln!("Cross-request prefix caching disabled");
    }
    for (id, mut request) in listener.incoming_requests().enumerate() {
        let (status, body) = match (request.method(), request.url()) {
            (&Method::Get, "/health") => (
                200,
                json!({"status": "ok", "backend": backend, "default_loops": default_loops}),
            ),
            (&Method::Get, "/v1/models") => (
                200,
                json!({"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]}),
            ),
            (&Method::Post, "/v1/chat/completions") => chat(
                model,
                tokenizer,
                default_loops,
                id,
                &mut request,
                cache.as_mut(),
            ),
            _ => (404, error("endpoint not found")),
        };
        let content_type =
            Header::from_bytes("Content-Type", "application/json").expect("valid HTTP header");
        let response = Response::from_string(body.to_string())
            .with_status_code(status)
            .with_header(content_type);
        if let Err(e) = request.respond(response) {
            eprintln!("write HTTP response: {e}");
        }
    }
    Ok(())
}

fn chat(
    model: &Model<'_>,
    tokenizer: &Tokenizer,
    default_loops: usize,
    id: usize,
    request: &mut Request,
    cache: Option<&mut PrefixCache>,
) -> (u16, Value) {
    let mut body = Vec::new();
    if request
        .body_length()
        .is_some_and(|bytes| bytes as u64 > MAX_BODY)
    {
        return (413, error("request body exceeds 64 KiB"));
    }
    if let Err(e) = request
        .as_reader()
        .take(MAX_BODY + 1)
        .read_to_end(&mut body)
    {
        return (400, error(&e.to_string()));
    }
    if body.len() as u64 > MAX_BODY {
        return (413, error("request body exceeds 64 KiB"));
    }

    let generation = (|| -> Result<_> {
        let chat: Chat = serde_json::from_slice(&body)?;
        ensure!(
            chat.model.as_deref().unwrap_or(MODEL_NAME) == MODEL_NAME,
            "model must be {MODEL_NAME}"
        );
        ensure!(
            !chat.stream.unwrap_or(false),
            "streaming responses are unavailable"
        );
        ensure!(
            chat.temperature.unwrap_or(0.0) == 0.0,
            "temperature must be 0 for greedy decoding"
        );
        let enable_thinking = chat.enable_thinking.unwrap_or(true);
        let limit = chat
            .max_completion_tokens
            .or(chat.max_tokens)
            .unwrap_or(if enable_thinking { 256 } else { 32 });
        ensure!(
            (1..=512).contains(&limit),
            "max_tokens must be 1 through 512"
        );
        let generation = Generation::prepare(
            tokenizer,
            &chat.messages,
            chat.loops.unwrap_or(default_loops),
            limit,
            MAX_CONTEXT,
            chat.adaptive_loops,
            enable_thinking,
        )?;
        Ok((generation, chat.cache_prompt.unwrap_or(true)))
    })();
    match generation {
        Ok((generation, cache_prompt)) => {
            match generation.run(model, tokenizer, cache.filter(|_| cache_prompt), |_| Ok(())) {
                Ok(result) => {
                    let created = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs();
                    let mut message = json!({"role": "assistant", "content": result.text});
                    if let Some(reasoning) = result.reasoning_content {
                        message["reasoning_content"] = json!(reasoning);
                    }
                    (
                        200,
                        json!({
                            "id": format!("chatcmpl-local-{id}"),
                            "object": "chat.completion",
                            "created": created,
                            "model": MODEL_NAME,
                            "choices": [{
                                "index": 0,
                                "message": message,
                                "finish_reason": result.finish_reason
                            }],
                            "usage": {
                                "prompt_tokens": result.stats.prompt_tokens,
                                "prompt_tokens_details": {"cached_tokens": result.stats.cached_prompt_tokens},
                                "completion_tokens": result.stats.completion_tokens,
                                "total_tokens": result.stats.prompt_tokens + result.stats.completion_tokens
                            },
                            "timings": result.stats
                        }),
                    )
                }
                Err(e) => (500, error(&format!("{e:#}"))),
            }
        }
        Err(e) => (400, error(&format!("{e:#}"))),
    }
}

fn error(message: &str) -> Value {
    json!({"error": {"message": message}})
}
