use crate::model::{Checkpoint, MAX_LOOPS, Model, Session, VOCAB};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use tokenizers::Tokenizer;

pub const MODEL_NAME: &str = "dory2";

#[derive(Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Serialize)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
}

pub struct Completion {
    pub text: String,
    pub stats: Stats,
    pub finish_reason: &'static str,
}

pub struct Generation {
    ids: Vec<u32>,
    loops: usize,
    limit: usize,
}

#[derive(Default)]
pub(crate) struct PrefixCache(Option<CachedSession>);

struct CachedSession {
    loops: usize,
    tokens: Vec<u32>,
    session: Session,
    next: u32,
    prompt: Checkpoint,
    prompt_next: u32,
}

impl PrefixCache {
    fn resume(&mut self, ids: &[u32], loops: usize) -> Result<Option<(Session, usize, u32)>> {
        let Some(saved) = self.0.take().filter(|saved| saved.loops == loops) else {
            return Ok(None);
        };
        if ids.starts_with(&saved.tokens) {
            return Ok(Some((saved.session, saved.tokens.len(), saved.next)));
        }
        let position = saved.prompt.position;
        if ids.starts_with(&saved.tokens[..position]) {
            let mut session = saved.session;
            session.restore(saved.prompt)?;
            return Ok(Some((session, position, saved.prompt_next)));
        }
        Ok(None)
    }
}

impl Generation {
    pub fn prepare(
        tokenizer: &Tokenizer,
        messages: &[Message],
        loops: usize,
        limit: usize,
        context: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_LOOPS).contains(&loops),
            "loops must be 1 through {MAX_LOOPS}"
        );
        ensure!(limit > 0, "max tokens must be positive");
        let prompt = chat_prompt(messages)?;
        let encoding = tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("encode prompt: {e}"))?;
        let ids = encoding.get_ids();
        ensure!(
            !ids.is_empty() && ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid Dory token IDs"
        );
        ensure!(
            ids.len().saturating_add(limit) <= context,
            "prompt and generation exceed the {context}-token context limit"
        );
        Ok(Self {
            ids: ids.to_vec(),
            loops,
            limit,
        })
    }

    pub fn run(
        self,
        model: &Model<'_>,
        tokenizer: &Tokenizer,
        mut cache: Option<&mut PrefixCache>,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Completion> {
        let prefill_start = Instant::now();
        let caching = cache.is_some();
        let resumed = match cache.as_mut() {
            Some(cache) => cache.resume(&self.ids, self.loops)?,
            None => None,
        };
        let (mut session, reused, cached_next) = match resumed {
            Some((session, reused, next)) => (session, reused, Some(next)),
            None => (model.session(self.loops, self.ids.len())?, 0, None),
        };
        let next = if reused == self.ids.len() {
            cached_next.expect("logits for the fully cached prompt")
        } else {
            greedy(&model.forward(&mut session, &self.ids[reused..])?)?
        };
        let prefill_seconds = prefill_start.elapsed().as_secs_f64();
        let checkpoint = caching
            .then(|| session.checkpoint(self.ids.len()))
            .transpose()?;
        let prompt_tokens = self.ids.len();
        let mut tokens = self.ids;

        let mut decoder = tokenizer.decode_stream(true);
        let start = Instant::now();
        let mut generated = 0;
        let mut text = String::new();
        let mut token = next;
        let mut finish_reason = "length";
        while generated < self.limit {
            if matches!(token, 2 | 11) {
                finish_reason = "stop";
                break;
            }
            if let Some(piece) = decoder
                .step(token)
                .map_err(|e| anyhow::anyhow!("decode token: {e}"))?
            {
                emit(&piece)?;
                text.push_str(&piece);
            }
            generated += 1;
            if generated < self.limit {
                let following = greedy(&model.decode(&mut session, token)?)?;
                if caching {
                    tokens.push(token);
                }
                token = following;
            }
        }

        let decode_seconds = start.elapsed().as_secs_f64();
        if let (Some(cache), Some(prompt)) = (cache, checkpoint) {
            cache.0 = Some(CachedSession {
                loops: self.loops,
                tokens,
                session,
                next: token,
                prompt,
                prompt_next: next,
            });
        }
        Ok(Completion {
            text,
            stats: Stats {
                prompt_tokens,
                cached_prompt_tokens: reused,
                completion_tokens: generated,
                prefill_seconds,
                decode_seconds,
            },
            finish_reason,
        })
    }
}

// The checkpoint's chat format with thinking disabled and no tool definitions.
fn chat_prompt(messages: &[Message]) -> Result<String> {
    let (system, turns) = match messages.split_first() {
        Some((first, rest)) if first.role == "system" => (first.content.as_str(), rest),
        _ => ("", messages),
    };
    ensure!(turns.len() % 2 == 1, "messages must end with a user turn");
    let mut prompt = format!("<|im_start|>system\n{system}<|im_end|>\n");
    for (index, turn) in turns.iter().enumerate() {
        let role = if index % 2 == 0 { "user" } else { "assistant" };
        ensure!(
            turn.role == role && !turn.content.trim().is_empty(),
            "expected a nonempty {role} message"
        );
        let prefix = if role == "assistant" {
            "<think></think>"
        } else {
            ""
        };
        prompt.push_str(&format!(
            "<|im_start|>{role}\n{prefix}{}<|im_end|>\n",
            turn.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n<think></think>");
    Ok(prompt)
}

fn greedy(logits: &[f32]) -> Result<u32> {
    let mut best = (0, f32::NEG_INFINITY);
    for (id, &logit) in logits.iter().enumerate() {
        ensure!(
            logit.is_finite(),
            "model produced a non-finite logit at token {id}"
        );
        if logit > best.1 {
            best = (id as u32, logit);
        }
    }
    Ok(best.0)
}
