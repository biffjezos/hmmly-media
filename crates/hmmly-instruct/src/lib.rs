//! The instruction format a model is trained on.
//!
//! A plain language model continues text: asked in words for a story, it tends
//! to continue the request instead. So it is trained on a fixed format:
//!
//! ```text
//! BOS TASK form=novel; words=medium; about: two people in space STORY <text> EOS
//! ```
//!
//! `TASK` and `STORY` are single tokens of [`hmmly_tokenizer`].
//! [`synthesize_examples`] makes training examples from real text by pairing
//! each chunk with the instruction that would have asked for it. The model that
//! generates, and the decision when to stop, are not part of this crate.

use std::fmt::Write as _;

use hmmly_tokenizer::{BOS, EOS, Encoding, STORY, TASK, Tokenizer, TokenizerError};

mod synthesize;

pub use synthesize::{request_for_text, synthesize_examples};

/// The kind of thing being asked for. This is what the model conditions
/// its formatting on: prose paragraphs versus scene headings and
/// character cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// Prose.
    Novel,
    /// Scene headings and character cues.
    Screenplay,
    /// An allegory.
    Allegory,
    /// Nothing in the prompt said. Training examples get a concrete form
    /// (it's derived from the text), so this only appears at generation
    /// time and means "the model picks".
    Unspecified,
}

impl Form {
    /// The token written into the instruction. Stable: changing these
    /// strings changes what every checkpoint was trained against.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Form::Novel => "novel",
            Form::Screenplay => "screenplay",
            Form::Allegory => "allegory",
            Form::Unspecified => "any",
        }
    }
}

/// A generation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    /// The form asked for.
    pub form: Form,
    /// Target length in words, if one is set.
    pub target_words: Option<usize>,
    /// What it should be about.
    pub subject: String,
    /// A work or idea it should draw on ("Plato's allegory of the
    /// cave"), kept separate from the subject because they play
    /// different roles: the subject is what happens, this is what it
    /// rhymes with.
    pub reference: Option<String>,
}

impl Request {
    /// A prompt taken as written: it is the subject, nothing else is set.
    #[must_use]
    pub fn plain(subject: &str) -> Request {
        Request {
            form: Form::Unspecified,
            target_words: None,
            subject: subject.trim().to_string(),
            reference: None,
        }
    }

    /// The canonical instruction line — exactly what goes between the
    /// `TASK` and `STORY` tokens, in training and at generation time
    /// alike. Any divergence between the two is a silent quality bug, so
    /// there is one function and both paths call it.
    #[must_use]
    pub fn instruction(&self) -> String {
        let mut out = format!("form={}", self.form.as_str());
        if let Some(words) = self.target_words {
            // Bucketed, not exact. The model cannot count, and training
            // it against exact word counts teaches it a number it can't
            // honour; buckets are a length *register* it can learn -
            // "this is a short one" - while the actual stopping is done
            // by the caller, which can count.
            // Writing to a `String` cannot fail.
            let _ = write!(out, "; words={}", bucket_words(words));
        }
        if !self.subject.is_empty() {
            let _ = write!(out, "; about: {}", self.subject);
        }
        if let Some(reference) = &self.reference {
            let _ = write!(out, "; echoing: {reference}");
        }
        out
    }

    /// Token ids for the instruction, ending with `STORY`: give this to the
    /// generator and it produces the answer.
    ///
    /// # Errors
    ///
    /// The tokenizer's errors.
    pub fn to_prompt_tokens(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>, TokenizerError> {
        let mut tokens = vec![BOS, TASK];
        tokens.extend(tokenizer.encode(&self.instruction(), &mut Encoding::Plain)?);
        tokens.push(STORY);
        Ok(tokens)
    }

    /// One training example: the instruction, the text that answers it, and
    /// the document boundary.
    ///
    /// # Errors
    ///
    /// The tokenizer's errors.
    pub fn to_training_tokens(
        &self,
        tokenizer: &Tokenizer,
        answer: &str,
    ) -> Result<Vec<u32>, TokenizerError> {
        let mut tokens = self.to_prompt_tokens(tokenizer)?;
        tokens.extend(tokenizer.encode(answer, &mut Encoding::Plain)?);
        tokens.push(EOS);
        Ok(tokens)
    }
}

/// Length buckets the model is trained on. See `Request::instruction`.
fn bucket_words(words: usize) -> &'static str {
    match words {
        0..=150 => "very-short",
        151..=400 => "short",
        401..=900 => "medium",
        901..=2000 => "long",
        _ => "very-long",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Request {
        Request {
            form: Form::Novel,
            target_words: Some(700),
            subject: "two people in space".into(),
            reference: Some("Plato's allegory of the cave".into()),
        }
    }

    #[test]
    fn renders_a_stable_instruction_line() {
        assert_eq!(
            full().instruction(),
            "form=novel; words=medium; about: two people in space; echoing: Plato's allegory of the cave"
        );
    }

    #[test]
    fn word_counts_are_bucketed_not_verbatim() {
        // The model can't count, so it's trained on a register rather
        // than a number it would have to honour exactly.
        let short = Request {
            target_words: Some(100),
            ..full()
        }
        .instruction();
        let long = Request {
            target_words: Some(1500),
            ..full()
        }
        .instruction();
        assert!(short.contains("words=very-short"), "{short}");
        assert!(long.contains("words=long"), "{long}");
    }

    #[test]
    fn a_plain_prompt_is_the_whole_subject() {
        let request = Request::plain("  two astronauts and a locked door ");
        assert_eq!(request.form, Form::Unspecified);
        assert_eq!(request.target_words, None);
        assert_eq!(request.subject, "two astronauts and a locked door");
        assert_eq!(request.reference, None);
    }

    #[test]
    fn prompt_tokens_are_bracketed_by_the_special_tokens() {
        let t = Tokenizer::byte_level();
        let request = full();
        let tokens = request.to_prompt_tokens(&t).unwrap();
        assert_eq!(tokens[0], BOS);
        assert_eq!(tokens[1], TASK);
        assert_eq!(*tokens.last().unwrap(), STORY);
        // The instruction survives a round trip, since it's what the
        // model has to read.
        let body = t.decode(&tokens[2..tokens.len() - 1]).unwrap();
        assert_eq!(body, request.instruction());
    }

    #[test]
    fn training_tokens_end_the_document() {
        let t = Tokenizer::byte_level();
        let tokens = Request::plain("a story about rain")
            .to_training_tokens(&t, "It rained.")
            .unwrap();
        assert_eq!(*tokens.last().unwrap(), EOS);
        assert!(t.decode(&tokens).unwrap().ends_with("It rained."));
    }
}
