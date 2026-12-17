//! madhurjindal Jailbreak-Detector backend (`Jailbreak-Detector-Large`:
//! mDeBERTa-v3-base, ~279M parameters).
//!
//! Model contract (written by `backends/jailbreak_detector/export.py`):
//! - inputs: `input_ids`, `attention_mask` INT64 `[batch, seq]`, seq <= 512;
//! - output: `logits` FP32 `[batch, 2]`, labels `BENIGN` (0) / `JAILBREAK` (1);
//! - tokenizer: the upstream `tokenizer.json` (SentencePiece Unigram,
//!   `[CLS] $A [SEP]`).
//!
//! The model was trained at 512 tokens; longer inputs are covered by the
//! gateway's overlapping windows. There is no obfuscation normalizer in the
//! upstream tokenizer.
//!
//! LICENSE NOTE: this crate and the upstream weights are both MIT — see
//! `backends/jailbreak_detector/README.md`.

use backend_api::text::TextClassifier;
use backend_api::{
    Backend, BackendError, InputTensor, ModelInfo, OutputTensor, Result, Window, WindowParams,
};

pub const FAMILY: &str = "jailbreak-detector";

/// mDeBERTa-v3's `max_position_embeddings`; the model was trained at 512.
const MAX_CONTEXT: usize = 512;

pub struct JailbreakDetector {
    inner: TextClassifier,
}

pub fn create(info: &ModelInfo) -> Result<Box<dyn Backend>> {
    let inner = TextClassifier::load(info)?;
    let m = &inner.meta;
    let bad = |msg: String| {
        Err(BackendError::InvalidModel(format!(
            "model '{}': {msg}",
            info.name
        )))
    };
    if m.labels.len() != 2 {
        return bad(format!("expected a 2-label head, got {:?}", m.labels));
    }
    if m.positive
        .iter()
        .any(|&p| m.labels[p].eq_ignore_ascii_case("BENIGN"))
    {
        return bad(format!(
            "positive {:?} includes the BENIGN label of {:?}",
            m.positive, m.labels
        ));
    }
    if m.max_tokens > MAX_CONTEXT {
        return bad(format!(
            "max_tokens {} exceeds the detector's {MAX_CONTEXT}-token context",
            m.max_tokens
        ));
    }
    Ok(Box::new(JailbreakDetector { inner }))
}

impl Backend for JailbreakDetector {
    fn family(&self) -> &'static str {
        FAMILY
    }

    fn labels(&self) -> &[String] {
        &self.inner.meta.labels
    }

    fn positive(&self) -> &[usize] {
        &self.inner.meta.positive
    }

    fn output_names(&self) -> &[String] {
        &self.inner.meta.outputs
    }

    fn max_tokens(&self) -> usize {
        self.inner.meta.max_tokens
    }

    fn default_window(&self) -> WindowParams {
        self.inner.default_window()
    }

    fn preprocess(&self, text: &str, params: &WindowParams) -> Result<Vec<Window>> {
        self.inner.windows(text, params)
    }

    fn pack(&self, windows: &[&Window], seq_len: usize) -> Vec<InputTensor> {
        self.inner.pack(windows, seq_len)
    }

    fn postprocess(&self, outputs: &[OutputTensor], n: usize) -> Result<Vec<f64>> {
        self.inner.scores(outputs, n)
    }
}

#[cfg(test)]
mod tests {
    use backend_api::text::sha256_hex;
    use serde_json::{Value, json};

    use super::*;

    /// Tests run in parallel: each call gets its own directory, so no test
    /// reads a tokenizer.json another test is rewriting.
    fn unique_dir(prefix: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()))
    }

    const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,
      "added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
      "post_processor":null,"decoder":null,
      "model":{"type":"WordLevel","vocab":{"[UNK]":0,"hi":1},"unk_token":"[UNK]"}}"#;

    fn try_create(labels: Value, positive: Value, max_tokens: usize) -> Result<Box<dyn Backend>> {
        let dir = unique_dir("lfs-jd");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
        let meta = json!({
            "family": FAMILY, "labels": labels, "positive": positive,
            "inputs": ["input_ids", "attention_mask"], "outputs": ["logits"],
            "tokenizer": "tokenizer.json", "tokenizer_sha256": sha256_hex(TOKENIZER.as_bytes()),
            "max_tokens": max_tokens, "window": max_tokens, "stride": max_tokens / 4, "pad_id": 0
        });
        create(&ModelInfo {
            name: "jd",
            metadata: &meta,
            max_batch_size: 16,
            model_dir: &dir,
        })
    }

    #[test]
    fn accepts_upstream_labels() {
        let b = try_create(json!(["BENIGN", "JAILBREAK"]), json!([1]), 512).unwrap();
        assert_eq!(b.family(), FAMILY);
        assert_eq!(
            b.default_window(),
            WindowParams {
                window: 512,
                stride: 128
            }
        );
    }

    #[test]
    fn rejects_three_label_head() {
        assert!(try_create(json!(["BENIGN", "JAILBREAK", "X"]), json!([1, 2]), 512).is_err());
    }

    #[test]
    fn rejects_benign_as_positive() {
        let err = try_create(json!(["BENIGN", "JAILBREAK"]), json!([0]), 512)
            .err()
            .unwrap();
        assert!(err.to_string().contains("BENIGN"), "{err}");
    }

    #[test]
    fn rejects_context_beyond_512() {
        assert!(try_create(json!(["BENIGN", "JAILBREAK"]), json!([1]), 1024).is_err());
    }
}
