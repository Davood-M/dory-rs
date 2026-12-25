use anyhow::Result;
use tokenizers::Tokenizer;

pub(super) const END_TAG: &str = "</think>";

pub(super) fn decode(
    tokenizer: &Tokenizer,
    ids: &[u32],
    end_token: u32,
) -> Result<(String, String)> {
    // The opening tag is in the prompt. The dedicated closing token marks
    // the transition from reasoning to the answer.
    let (reasoning, answer) = match ids.iter().position(|&id| id == end_token) {
        Some(end) => (&ids[..end], &ids[end + 1..]),
        None => (ids, &[][..]),
    };
    let decode = |segment| {
        tokenizer
            .decode(segment, true)
            .map_err(|e| anyhow::anyhow!("decode thinking response: {e}"))
    };
    Ok((decode(reasoning)?, decode(answer)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{Message, chat_prompt};
    use tokenizers::{AddedToken, models::wordlevel::WordLevel};

    #[test]
    fn splits_at_the_closing_token_and_handles_an_unfinished_trace() -> Result<()> {
        let model = WordLevel::builder()
            .vocab(
                [(String::from("reason"), 0), (String::from("answer"), 1)]
                    .into_iter()
                    .collect(),
            )
            .build()
            .map_err(|error| anyhow::anyhow!("build test tokenizer: {error}"))?;
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.add_tokens(&[AddedToken::from(END_TAG, false)]);
        let end = tokenizer.token_to_id(END_TAG).unwrap();

        assert_eq!(
            decode(&tokenizer, &[0, end, 1], end)?,
            ("reason".into(), "answer".into())
        );
        assert_eq!(
            decode(&tokenizer, &[0], end)?,
            ("reason".into(), String::new())
        );
        assert_eq!(
            decode(&tokenizer, &[end, 1], end)?,
            (String::new(), "answer".into())
        );
        Ok(())
    }

    #[test]
    fn only_the_current_assistant_turn_opens_a_thinking_block() -> Result<()> {
        let messages = [
            Message {
                role: "user".into(),
                content: "Question".into(),
            },
            Message {
                role: "assistant".into(),
                content: "Answer".into(),
            },
            Message {
                role: "user".into(),
                content: "Follow-up".into(),
            },
        ];
        let prefix = concat!(
            "<|im_start|>system\n<|im_end|>\n",
            "<|im_start|>user\nQuestion<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>Answer<|im_end|>\n",
            "<|im_start|>user\nFollow-up<|im_end|>\n",
            "<|im_start|>assistant\n"
        );
        assert_eq!(
            chat_prompt(&messages, false)?,
            format!("{prefix}<think></think>")
        );
        assert_eq!(chat_prompt(&messages, true)?, format!("{prefix}<think>\n"));
        Ok(())
    }
}
