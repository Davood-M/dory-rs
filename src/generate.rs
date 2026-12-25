use crate::model::{Checkpoint, MAX_LOOPS, Model, Session, VOCAB};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use tokenizers::Tokenizer;

mod thinking;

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
    #[serde(skip_serializing_if = "Option::is_none")]
    adaptive_loops: Option<AdaptiveStats>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AdaptiveLoops {
    max_loops: usize,
    min_logit_margin: f32,
}

#[derive(Serialize)]
struct AdaptiveStats {
    start_loops: usize,
    final_loops: usize,
    escalated_after_tokens: Option<usize>,
    reused_tokens: usize,
    replayed_tokens: usize,
    replay_seconds: f64,
}

struct AdaptiveRun {
    config: AdaptiveLoops,
    stats: AdaptiveStats,
}

impl AdaptiveRun {
    fn new(config: AdaptiveLoops, loops: usize) -> Self {
        Self {
            config,
            stats: AdaptiveStats {
                start_loops: loops,
                final_loops: loops,
                escalated_after_tokens: None,
                reused_tokens: 0,
                replayed_tokens: 0,
                replay_seconds: 0.0,
            },
        }
    }

    fn can_escalate(&self) -> bool {
        self.stats.final_loops < self.config.max_loops && self.config.min_logit_margin > 0.0
    }
}

pub struct Completion {
    pub text: String,
    pub reasoning_content: Option<String>,
    pub stats: Stats,
    pub finish_reason: &'static str,
}

pub struct Generation {
    ids: Vec<u32>,
    loops: usize,
    limit: usize,
    adaptive_loops: Option<AdaptiveLoops>,
    thinking_end: Option<u32>,
}

#[derive(Default)]
pub(crate) struct PrefixCache([Option<CachedSession>; MAX_LOOPS]);

struct CachedSession {
    tokens: Vec<u32>,
    active: ActiveSession,
}

#[derive(Clone, Copy)]
struct Prediction {
    token: u32,
    margin: f32,
}

struct SavedPrefix {
    checkpoint: Checkpoint,
    next: Prediction,
}

struct ActiveSession {
    loops: usize,
    session: Session,
    next: Prediction,
    prefix: Option<SavedPrefix>,
}

impl ActiveSession {
    fn save_prefix(&mut self, position: usize) -> Result<()> {
        if !self
            .prefix
            .as_ref()
            .is_some_and(|saved| saved.checkpoint.position == position)
        {
            self.prefix = Some(SavedPrefix {
                checkpoint: self.session.checkpoint(position)?,
                next: self.next,
            });
        }
        Ok(())
    }
}

impl PrefixCache {
    fn resume(&mut self, ids: &[u32], loops: usize) -> Result<Option<(ActiveSession, usize)>> {
        let slot = &mut self.0[loops - 1];
        let Some(saved) = slot.as_ref() else {
            return Ok(None);
        };
        let reused = if ids.starts_with(&saved.tokens) {
            saved.tokens.len()
        } else if let Some(prefix) = saved.active.prefix.as_ref()
            && ids.starts_with(&saved.tokens[..prefix.checkpoint.position])
        {
            prefix.checkpoint.position
        } else {
            return Ok(None);
        };

        let saved = slot.take().expect("matched cache entry");
        let mut active = saved.active;
        if reused < saved.tokens.len() {
            let prefix = active.prefix.as_ref().expect("matched prefix checkpoint");
            active.session.restore(&prefix.checkpoint)?;
            active.next = prefix.next;
        }
        Ok(Some((active, reused)))
    }

    fn save(&mut self, tokens: Vec<u32>, active: ActiveSession) {
        let slot = active.loops - 1;
        self.0[slot] = Some(CachedSession { tokens, active });
    }
}

impl Generation {
    pub(crate) fn prepare(
        tokenizer: &Tokenizer,
        messages: &[Message],
        loops: usize,
        limit: usize,
        context: usize,
        adaptive_loops: Option<AdaptiveLoops>,
        enable_thinking: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_LOOPS).contains(&loops),
            "loops must be 1 through {MAX_LOOPS}"
        );
        if let Some(config) = &adaptive_loops {
            ensure!(
                (loops..=MAX_LOOPS).contains(&config.max_loops),
                "adaptive_loops.max_loops must be between loops and {MAX_LOOPS}"
            );
            ensure!(
                config.min_logit_margin.is_finite() && config.min_logit_margin >= 0.0,
                "adaptive_loops.min_logit_margin must be finite and nonnegative"
            );
        }
        ensure!(limit > 0, "max tokens must be positive");
        let thinking_end = enable_thinking
            .then(|| {
                tokenizer.token_to_id(thinking::END_TAG).ok_or_else(|| {
                    anyhow::anyhow!("tokenizer is missing the end-of-thinking token")
                })
            })
            .transpose()?;
        let prompt = chat_prompt(messages, enable_thinking)?;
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
            adaptive_loops,
            thinking_end,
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
        let mut adaptive = self
            .adaptive_loops
            .map(|config| AdaptiveRun::new(config, self.loops));
        let caching = cache.is_some();
        let prompt_tokens = self.ids.len();
        let (mut active, reused) = prefill(
            model,
            cache.as_deref_mut(),
            self.loops,
            &self.ids,
            adaptive.as_ref().is_some_and(AdaptiveRun::can_escalate),
        )?;
        maybe_escalate(
            model,
            &mut active,
            cache.as_deref_mut(),
            adaptive.as_mut(),
            &self.ids,
            prompt_tokens,
        )?;
        let prefill_seconds = prefill_start.elapsed().as_secs_f64();
        if caching {
            active.save_prefix(prompt_tokens)?;
        }
        let mut tokens = self.ids;

        let mut decoder = tokenizer.decode_stream(true);
        let mut thinking_ids = self.thinking_end.map(|_| Vec::new());
        let start = Instant::now();
        let mut generated = 0;
        let mut text = String::new();
        let mut finish_reason = "length";
        while generated < self.limit {
            let token = active.next.token;
            if matches!(token, 2 | 11) {
                finish_reason = "stop";
                break;
            }
            if let Some(ids) = thinking_ids.as_mut() {
                ids.push(token);
            } else if let Some(piece) = decoder
                .step(token)
                .map_err(|e| anyhow::anyhow!("decode token: {e}"))?
            {
                emit(&piece)?;
                text.push_str(&piece);
            }
            generated += 1;
            if generated < self.limit {
                let logits = model.decode(&mut active.session, token)?;
                let can_escalate = adaptive.as_ref().is_some_and(AdaptiveRun::can_escalate);
                if caching || can_escalate {
                    tokens.push(token);
                }
                active.next = predict(&logits, caching || can_escalate)?;
                maybe_escalate(
                    model,
                    &mut active,
                    cache.as_deref_mut(),
                    adaptive.as_mut(),
                    &tokens,
                    prompt_tokens,
                )?;
            }
        }

        let reasoning_content = if let Some((end, ids)) = self.thinking_end.zip(thinking_ids) {
            let (reasoning, answer) = thinking::decode(tokenizer, &ids, end)?;
            if !answer.is_empty() {
                emit(&answer)?;
            }
            text = answer;
            Some(reasoning)
        } else {
            None
        };
        let decode_seconds = start.elapsed().as_secs_f64();
        if let Some(cache) = cache {
            cache.save(tokens, active);
        }
        Ok(Completion {
            text,
            reasoning_content,
            stats: Stats {
                prompt_tokens,
                cached_prompt_tokens: reused,
                completion_tokens: generated,
                prefill_seconds,
                decode_seconds,
                adaptive_loops: adaptive.map(|run| run.stats),
            },
            finish_reason,
        })
    }
}

// The checkpoint's chat format without tool definitions or historical reasoning.
fn chat_prompt(messages: &[Message], enable_thinking: bool) -> Result<String> {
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
    prompt.push_str("<|im_start|>assistant\n");
    prompt.push_str(if enable_thinking {
        "<think>\n"
    } else {
        "<think></think>"
    });
    Ok(prompt)
}

fn prefill(
    model: &Model<'_>,
    cache: Option<&mut PrefixCache>,
    loops: usize,
    history: &[u32],
    needs_margin: bool,
) -> Result<(ActiveSession, usize)> {
    let track_margin = needs_margin || cache.is_some();
    let resumed = cache
        .map(|cache| cache.resume(history, loops))
        .transpose()?
        .flatten();
    if let Some((mut active, reused)) = resumed {
        if reused < history.len() {
            let logits = model.forward(&mut active.session, &history[reused..])?;
            active.next = predict(&logits, track_margin)?;
        }
        return Ok((active, reused));
    }

    let mut session = model.session(loops, history.len())?;
    let next = predict(&model.forward(&mut session, history)?, track_margin)?;
    Ok((
        ActiveSession {
            loops,
            session,
            next,
            prefix: None,
        },
        0,
    ))
}

fn maybe_escalate(
    model: &Model<'_>,
    active: &mut ActiveSession,
    mut cache: Option<&mut PrefixCache>,
    adaptive: Option<&mut AdaptiveRun>,
    history: &[u32],
    prompt_tokens: usize,
) -> Result<()> {
    let Some(run) = adaptive.filter(|run| run.can_escalate()) else {
        return Ok(());
    };
    if active.next.margin >= run.config.min_logit_margin {
        return Ok(());
    }

    // Dory conditions every pass on total K. Resume only a matching checkpoint
    // at the target depth and run the remaining accepted tokens there.
    let start = Instant::now();
    let loops = run.config.max_loops;
    let (mut upgraded, reused) = prefill(model, cache.as_deref_mut(), loops, history, false)?;
    run.stats.replay_seconds = start.elapsed().as_secs_f64();
    run.stats.final_loops = loops;
    run.stats.escalated_after_tokens = Some(history.len() - prompt_tokens);
    run.stats.reused_tokens = reused;
    run.stats.replayed_tokens = history.len() - reused;

    if cache.is_some() && history.len() > prompt_tokens && upgraded.prefix.is_none() {
        // A cold switch inside a reply can provide a new rewind point for the
        // same accepted prefix on the next request.
        upgraded.save_prefix(history.len())?;
    }
    let mut previous = std::mem::replace(active, upgraded);
    if let Some(cache) = cache {
        if history.len() == prompt_tokens {
            previous.save_prefix(prompt_tokens)?;
        }
        cache.save(history.to_vec(), previous);
    }
    Ok(())
}

fn predict(logits: &[f32], track_margin: bool) -> Result<Prediction> {
    let (token, margin) = if track_margin {
        rank::<true>(logits)?
    } else {
        rank::<false>(logits)?
    };
    Ok(Prediction { token, margin })
}

fn rank<const MARGIN: bool>(logits: &[f32]) -> Result<(u32, f32)> {
    let mut best = (0, f32::NEG_INFINITY);
    let mut runner_up = f32::NEG_INFINITY;
    for (id, &logit) in logits.iter().enumerate() {
        ensure!(
            logit.is_finite(),
            "model produced a non-finite logit at token {id}"
        );
        if logit > best.1 {
            if MARGIN {
                runner_up = best.1;
            }
            best = (id as u32, logit);
        } else if MARGIN && logit > runner_up {
            runner_up = logit;
        }
    }
    Ok((best.0, if MARGIN { best.1 - runner_up } else { 0.0 }))
}

#[cfg(test)]
mod tests {
    use super::rank;
    use anyhow::Result;

    #[test]
    fn ranking_keeps_the_greedy_tie_break_and_measures_the_top_two_gap() -> Result<()> {
        assert_eq!(rank::<true>(&[5.0, 1.0, 4.0, 8.0, 7.0])?, (3, 1.0));
        let tied = [0.0, 3.0, 1.0, 3.0];
        assert_eq!(rank::<true>(&tied)?, (1, 0.0));
        assert_eq!(rank::<false>(&tied)?.0, 1);
        Ok(())
    }
}
