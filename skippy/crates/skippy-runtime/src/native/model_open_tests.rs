use super::{RuntimeConfig, StageModel};
use anyhow::{Context, Result, ensure};
use skippy_ffi::{SkippyRuntimeEventReporterV1, SkippyRuntimeEventV1};
use std::sync::atomic::{AtomicUsize, Ordering};

unsafe extern "C" {
    fn skippy_set_runtime_event_reporter(
        reporter: *const SkippyRuntimeEventReporterV1,
    ) -> skippy_ffi::Status;
    fn skippy_clear_runtime_event_reporter();
}

static UNLOADS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn observe_unload(event: *const SkippyRuntimeEventV1, _: *mut std::ffi::c_void) {
    // SAFETY: the native reporter lends the record until its callback returns.
    if let Some(event) = unsafe { event.as_ref() }
        && event.kind == skippy_ffi::RUNTIME_EVENT_KIND_UNLOAD_COMPLETED
        && event.model_id != 0
    {
        UNLOADS.fetch_add(1, Ordering::Relaxed);
    }
}

struct Reporter;

impl Drop for Reporter {
    fn drop(&mut self) {
        // SAFETY: clearing waits for callbacks before the test ends.
        unsafe { skippy_clear_runtime_event_reporter() };
    }
}

#[test]
#[ignore = "requires SKIPPY_CORRECTNESS_MODEL and a native runtime"]
fn rejected_projector_unloads_the_opened_model() -> Result<()> {
    crate::test_support::require_native_runtime();
    let path = std::env::var_os("SKIPPY_CORRECTNESS_MODEL")
        .context("SKIPPY_CORRECTNESS_MODEL is required")?;
    let layers = crate::ModelInfo::open(&path)?
        .tensors()?
        .iter()
        .filter_map(|tensor| tensor.layer_index)
        .max()
        .context("fixture has no layers")?
        + 1;
    let reporter = SkippyRuntimeEventReporterV1 {
        abi_version: crate::runtime_events::RUNTIME_EVENT_V1_ABI_VERSION,
        struct_size: std::mem::size_of::<SkippyRuntimeEventReporterV1>() as u32,
        callback: Some(observe_unload),
        user_data: std::ptr::null_mut(),
    };
    // SAFETY: the reporter layout is current and its callback has static lifetime.
    let status = unsafe { skippy_set_runtime_event_reporter(&reporter) };
    ensure!(
        status == skippy_ffi::Status::Ok,
        "native reporter unavailable"
    );
    let _reporter = Reporter;
    UNLOADS.store(0, Ordering::Relaxed);
    let config = RuntimeConfig {
        layer_end: layers,
        ctx_size: 128,
        lane_count: 1,
        selected_backend_device: Some("CPU".into()),
        // Reject after native model allocation, before loading a projector.
        projector_path: Some("invalid\0projector.gguf".into()),
        ..RuntimeConfig::default()
    };
    let error = StageModel::open(path, &config)
        .err()
        .context("invalid projector unexpectedly loaded")?;
    ensure!(error.to_string().contains("interior NUL"), "{error:#}");
    ensure!(
        UNLOADS.load(Ordering::Relaxed) == 1,
        "projector refusal did not unload its native model"
    );
    Ok(())
}

/// Exercise the complete RAM-backed SafeTensors -> native llama.cpp model-open
/// path using a tiny synthetic Llama checkpoint. No checkpoint or metadata is
/// written to the filesystem.
#[test]
fn opens_tiny_safetensors_checkpoint_from_memory_in_native_runtime() -> Result<()> {
    use serde_json::{Value, json};
    use skippy_model::{
        gguf_template::{MetadataOptions, metadata_from_hf_config_values},
        gguf_writer::DirectCheckpoint,
        hf_checkpoint::SafetensorFile,
    };
    use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

    fn add_tensor(tensors: &mut Vec<(String, Vec<u64>, Vec<u8>)>, name: &str, shape: &[u64]) {
        let count = shape.iter().product::<u64>() as usize;
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        tensors.push((name.to_string(), shape.to_vec(), bytes));
    }

    use super::{RuntimeConfig, StageModel};
use anyhow::{Context, Result, ensure};
use skippy_ffi::{SkippyRuntimeEventReporterV1, SkippyRuntimeEventV1};
use std::sync::atomic::{AtomicUsize, Ordering};

unsafe extern "C" {
    fn skippy_set_runtime_event_reporter(
        reporter: *const SkippyRuntimeEventReporterV1,
    ) -> skippy_ffi::Status;
    fn skippy_clear_runtime_event_reporter();
}

static UNLOADS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn observe_unload(event: *const SkippyRuntimeEventV1, _: *mut std::ffi::c_void) {
    // SAFETY: the native reporter lends the record until its callback returns.
    if let Some(event) = unsafe { event.as_ref() }
        && event.kind == skippy_ffi::RUNTIME_EVENT_KIND_UNLOAD_COMPLETED
        && event.model_id != 0
    {
        UNLOADS.fetch_add(1, Ordering::Relaxed);
    }
}

struct Reporter;

impl Drop for Reporter {
    fn drop(&mut self) {
        // SAFETY: clearing waits for callbacks before the test ends.
        unsafe { skippy_clear_runtime_event_reporter() };
    }
}

#[test]
#[ignore = "requires SKIPPY_CORRECTNESS_MODEL and a native runtime"]
fn rejected_projector_unloads_the_opened_model() -> Result<()> {
    crate::test_support::require_native_runtime();
    let path = std::env::var_os("SKIPPY_CORRECTNESS_MODEL")
        .context("SKIPPY_CORRECTNESS_MODEL is required")?;
    let layers = crate::ModelInfo::open(&path)?
        .tensors()?
        .iter()
        .filter_map(|tensor| tensor.layer_index)
        .max()
        .context("fixture has no layers")?
        + 1;
    let reporter = SkippyRuntimeEventReporterV1 {
        abi_version: crate::runtime_events::RUNTIME_EVENT_V1_ABI_VERSION,
        struct_size: std::mem::size_of::<SkippyRuntimeEventReporterV1>() as u32,
        callback: Some(observe_unload),
        user_data: std::ptr::null_mut(),
    };
    // SAFETY: the reporter layout is current and its callback has static lifetime.
    let status = unsafe { skippy_set_runtime_event_reporter(&reporter) };
    ensure!(
        status == skippy_ffi::Status::Ok,
        "native reporter unavailable"
    );
    let _reporter = Reporter;
    UNLOADS.store(0, Ordering::Relaxed);
    let config = RuntimeConfig {
        layer_end: layers,
        ctx_size: 128,
        lane_count: 1,
        selected_backend_device: Some("CPU".into()),
        // Reject after native model allocation, before loading a projector.
        projector_path: Some("invalid\0projector.gguf".into()),
        ..RuntimeConfig::default()
    };
    let error = StageModel::open(path, &config)
        .err()
        .context("invalid projector unexpectedly loaded")?;
    ensure!(error.to_string().contains("interior NUL"), "{error:#}");
    ensure!(
        UNLOADS.load(Ordering::Relaxed) == 1,
        "projector refusal did not unload its native model"
    );
    Ok(())
}

/// Exercise the complete RAM-backed SafeTensors -> native llama.cpp model-open
/// path using a tiny synthetic Llama checkpoint. No checkpoint or metadata is
/// written to the filesystem.
#[test]
fn opens_tiny_safetensors_checkpoint_from_memory_in_native_runtime() -> Result<()> {
    use serde_json::{Value, json};
    use skippy_model::{
        gguf_template::{MetadataOptions, metadata_from_hf_config_values},
        gguf_writer::DirectCheckpoint,
        hf_checkpoint::SafetensorFile,
    };
    use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

    fn add_tensor(tensors: &mut Vec<(String, Vec<u64>, Vec<u8>)>, name: &str, shape: &[u64]) {
        let count = shape.iter().product::<u64>() as usize;
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        tensors.push((name.to_string(), shape.to_vec(), bytes));
    }

    fn safetensors_bytes(tensors: &[(String, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let mut offset = 0_u64;
        let mut header = BTreeMap::new();
        for (name, shape, data) in tensors {
            let end = offset + data.len() as u64;
            header.insert(
                name.clone(),
                json!({"dtype":"F32","shape":shape,"data_offsets":[offset,end]}),
            );
            offset = end;
        }
        let header = serde_json::to_vec(&Value::Object(header.into_iter().collect())).unwrap();
        let mut bytes = Vec::with_capacity(8 + header.len() + offset as usize);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        for (_, _, data) in tensors {
            bytes.extend_from_slice(data);
        }
        bytes
    }

    crate::test_support::require_native_runtime();

    let config_json = json!({
        "model_type":"llama",
        "vocab_size":4,
        "max_position_embeddings":128,
        "hidden_size":4,
        "intermediate_size":8,
        "num_hidden_layers":1,
        "num_attention_heads":2,
        "num_key_value_heads":1,
        "head_dim":2,
        "rope_theta":500000,
        "rms_norm_eps":1e-5
    });
    let tokenizer = json!({
        "model":{"type":"BPE","vocab":{
            "a":0,"b":1,"<|end_of_text|>":2,"<|start_header_id|>":3
        },"merges":["a b"]},
        "decoder":{"type":"ByteLevel"},
        "added_tokens":[
            {"id":2,"content":"<|end_of_text|>","special":true},
            {"id":3,"content":"<|start_header_id|>","special":true}
        ]
    });
    let tokenizer_config = json!({
        "eos_token":"<|end_of_text|>",
        "add_bos_token":true
    });

    let mut tensors = Vec::new();
    add_tensor(&mut tensors, "model.embed_tokens.weight", &[4, 4]);
    add_tensor(&mut tensors, "model.layers.0.input_layernorm.weight", &[4]);
    add_tensor(
        &mut tensors,
        "model.layers.0.self_attn.q_proj.weight",
        &[4, 4],
    );
    add_tensor(
        &mut tensors,
        "model.layers.0.self_attn.k_proj.weight",
        &[2, 4],
    );
    add_tensor(
        &mut tensors,
        "model.layers.0.self_attn.v_proj.weight",
        &[2, 4],
    );
    add_tensor(
        &mut tensors,
        "model.layers.0.self_attn.o_proj.weight",
        &[4, 4],
    );
    add_tensor(
        &mut tensors,
        "model.layers.0.post_attention_layernorm.weight",
        &[4],
    );
    add_tensor(&mut tensors, "model.layers.0.mlp.gate_proj.weight", &[8, 4]);
    add_tensor(&mut tensors, "model.layers.0.mlp.up_proj.weight", &[8, 4]);
    add_tensor(&mut tensors, "model.layers.0.mlp.down_proj.weight", &[4, 8]);
    add_tensor(&mut tensors, "model.norm.weight", &[4]);
    add_tensor(&mut tensors, "lm_head.weight", &[4, 4]);

    let metadata = metadata_from_hf_config_values(
        "ossin-ram-native-fixture",
        tensors.len(),
        &config_json,
        Some(&tokenizer),
        Some(&tokenizer_config),
        MetadataOptions::default(),
    )?;
    let shard: Arc<[u8]> = safetensors_bytes(&tensors).into();
    let safetensor = SafetensorFile::from_bytes(PathBuf::from("model.safetensors"), shard)?;
    let checkpoint = DirectCheckpoint::from_memory(
        "ossin-ram-native-fixture",
        &config_json,
        metadata,
        vec![safetensor],
        4096,
    )?;
    let runtime_config = RuntimeConfig {
        layer_end: 1,
        ctx_size: 32,
        lane_count: 1,
        n_gpu_layers: 0,
        selected_backend_device: Some("CPU".into()),
        ..RuntimeConfig::default()
    };

    let model = StageModel::open_safetensors_from_memory(
        checkpoint,
        crate::CheckpointQuantization::Preserve,
        &runtime_config,
    )?;
    ensure!(
        model.has_native_model(),
        "native model handle was not created"
    );
    ensure!(
        model.workload_info()?.kind == super::ModelWorkload::CausalGeneration,
        "synthetic checkpoint did not load as a causal-generation model"
    );

    // Go beyond model-open: run a real CPU prefill and one autoregressive
    // decode step using only token IDs and checkpoint tensors held in RAM.
    let mut session = model.create_session()?;
    session.prefill_chunk(&[1])?;
    let predicted = session.decode_step_sampled(2, None)?;
    ensure!(
        (0..4).contains(&predicted),
        "native decode returned token {predicted} outside the fixture vocabulary"
    );
    ensure!(
        session.token_count() == 2,
        "native session did not account for prefill and decode tokens"
    );
    Ok(())
}

/// Build a real two-layer GGUF inventory and ask the production native
/// planner for a contiguous two-stage split. This validates that the boundary
/// has matching planner-owned activation identities before either stage loads.
#[test]
fn plans_two_contiguous_native_stages_with_matching_activation_frontier() -> Result<()> {
    use serde_json::{Value, json};
    use skippy_model::{
        gguf_template::{MetadataOptions, metadata_from_hf_config_values},
        gguf_writer::{RawGgufWriteOptions, TensorSelection, write_raw_safetensors_gguf},
        tensor_map::TensorNameMap,
    };
    use std::{collections::BTreeMap, fs};

    fn add_tensor(tensors: &mut Vec<(String, Vec<u64>, Vec<u8>)>, name: &str, shape: &[u64]) {
        let count = shape.iter().product::<u64>() as usize;
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        tensors.push((name.to_string(), shape.to_vec(), bytes));
    }

    fn safetensors_bytes(tensors: &[(String, Vec<u64>, Vec<u8>)]) -> Result<Vec<u8>> {
        let mut offset = 0_u64;
        let mut header = BTreeMap::new();
        for (name, shape, data) in tensors {
            let end = offset + data.len() as u64;
            header.insert(
                name.clone(),
                json!({"dtype":"F32","shape":shape,"data_offsets":[offset,end]}),
            );
            offset = end;
        }
        let header = serde_json::to_vec(&Value::Object(header.into_iter().collect()))?;
        let mut bytes = Vec::with_capacity(8 + header.len() + offset as usize);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        for (_, _, data) in tensors {
            bytes.extend_from_slice(data);
        }
        Ok(bytes)
    }

    crate::test_support::require_native_runtime();

    let config_json = json!({
        "model_type":"llama",
        "vocab_size":4,
        "max_position_embeddings":128,
        "hidden_size":4,
        "intermediate_size":8,
        "num_hidden_layers":2,
        "num_attention_heads":2,
        "num_key_value_heads":1,
        "head_dim":2,
        "rope_theta":500000,
        "rms_norm_eps":1e-5
    });
    let tokenizer = json!({
        "model":{"type":"BPE","vocab":{
            "a":0,"b":1,"<|end_of_text|>":2,"<|start_header_id|>":3
        },"merges":["a b"]},
        "decoder":{"type":"ByteLevel"},
        "added_tokens":[
            {"id":2,"content":"<|end_of_text|>","special":true},
            {"id":3,"content":"<|start_header_id|>","special":true}
        ]
    });
    let tokenizer_config = json!({
        "eos_token":"<|end_of_text|>",
        "add_bos_token":true
    });

    let mut tensors = Vec::new();
    add_tensor(&mut tensors, "model.embed_tokens.weight", &[4, 4]);
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        add_tensor(
            &mut tensors,
            &format!("{prefix}.input_layernorm.weight"),
            &[4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[4, 4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[2, 4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[2, 4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[4, 4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[8, 4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.mlp.up_proj.weight"),
            &[8, 4],
        );
        add_tensor(
            &mut tensors,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[4, 8],
        );
    }
    add_tensor(&mut tensors, "model.norm.weight", &[4]);
    add_tensor(&mut tensors, "lm_head.weight", &[4, 4]);

    let metadata = metadata_from_hf_config_values(
        "ossin-two-stage-planner-fixture",
        tensors.len(),
        &config_json,
        Some(&tokenizer),
        Some(&tokenizer_config),
        MetadataOptions::default(),
    )?;
    let temp = tempfile::tempdir()?;
    let checkpoint_dir = temp.path().join("checkpoint");
    fs::create_dir_all(&checkpoint_dir)?;
    fs::write(
        checkpoint_dir.join("config.json"),
        serde_json::to_vec(&config_json)?,
    )?;
    fs::write(
        checkpoint_dir.join("model.safetensors"),
        safetensors_bytes(&tensors)?,
    )?;
    let gguf_path = temp.path().join("two-layer-fixture.gguf");
    write_raw_safetensors_gguf(
        &checkpoint_dir,
        &gguf_path,
        RawGgufWriteOptions {
            buffer_size: 4096,
            metadata: Some(metadata),
            tensor_name_map: TensorNameMap::HfToGguf,
            split: None,
            output_type: None,
            tensor_selection: TensorSelection::All,
        },
    )?;

    let plans = crate::plan_gguf_stage_runtime_plans(&gguf_path, &[(0, 1), (1, 2)], 32, 1)?;
    ensure!(plans.len() == 2, "planner did not return two stage plans");
    ensure!(
        !plans[0].activation_export_identities.is_empty(),
        "first stage has no activation export frontier"
    );
    ensure!(
        !plans[1].activation_import_identities.is_empty(),
        "second stage has no activation import frontier"
    );
    ensure!(
        plans[0].activation_export_identities == plans[1].activation_import_identities,
        "stage boundary activation identities do not match"
    );
    ensure!(
        plans[0].activation_export_bindings == plans[1].activation_import_bindings,
        "stage boundary activation bindings do not match"
    );
    Ok(())
}
