#[cfg(any(windows, target_os = "linux"))]
mod cuda;
mod generate;
mod mixers;
mod model;
mod server;
mod weights;

use anyhow::{Context, Result, ensure};
use generate::{Generation, Message};
use model::{Config, Model};
use safetensors::SafeTensors;
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};
use tokenizers::Tokenizer;
use weights::{Backend, Index, Weights};

const USAGE: &str = "Usage:\n  dory-rs <checkpoint-dir> <prompt> [loops=1] [max-new-tokens=32] [cpu|cuda]\n  dory-rs serve <checkpoint-dir> [cpu|cuda] [port=8080] [loops=1]";

fn main() -> Result<()> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    if args
        .first()
        .is_none_or(|arg| arg == "--help" || arg == "-h")
    {
        println!("{USAGE}");
        return Ok(());
    }
    let serve = args[0] == "serve";
    if serve {
        args.remove(0);
    }
    let mut args = args.into_iter();
    let directory = PathBuf::from(args.next().context(USAGE)?);
    let mut generation = None;
    let mut port = 8080;
    let mut server_loops = 1;
    let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load tokenizer.json: {e}"))?;
    let backend_name = if serve {
        let backend = args.next();
        if let Some(value) = args.next() {
            port = value
                .to_string_lossy()
                .parse()
                .context("port must be an integer between 0 and 65535")?;
        }
        if let Some(value) = args.next() {
            server_loops = value
                .to_string_lossy()
                .parse()
                .context("loops must be an integer")?;
            ensure!(
                (1..=model::MAX_LOOPS).contains(&server_loops),
                "loops must be 1 through {}",
                model::MAX_LOOPS
            );
        }
        backend
    } else {
        let prompt = args
            .next()
            .and_then(|s| s.into_string().ok())
            .context(USAGE)?;
        let loops = args
            .next()
            .map(|s| s.to_string_lossy().parse())
            .transpose()
            .context("loops must be an integer")?
            .unwrap_or(1);
        let limit = args
            .next()
            .map(|s| s.to_string_lossy().parse())
            .transpose()
            .context("max-new-tokens must be an integer")?
            .unwrap_or(32);
        let messages = [Message {
            role: "user".into(),
            content: prompt,
        }];
        generation = Some(Generation::prepare(
            &tokenizer, &messages, loops, limit, 262_144, None, false,
        )?);
        args.next()
    };
    ensure!(args.next().is_none(), "{USAGE}");
    let backend_name = backend_name
        .as_deref()
        .and_then(|s| s.to_str())
        .unwrap_or("cpu");
    let load_started = Instant::now();
    let backend = Backend::init(backend_name)?;

    let config: Config = serde_json::from_slice(
        &fs::read(directory.join("config.json")).context("read config.json")?,
    )?;
    let index: Index = serde_json::from_slice(
        &fs::read(directory.join("model.safetensors.index.json"))
            .context("read model.safetensors.index.json")?,
    )?;
    let files = index.files(&directory)?;
    let shards = files
        .iter()
        .map(|(name, map)| {
            let tensors = SafeTensors::deserialize(map).with_context(|| format!("read {name}"))?;
            Ok((name.as_str(), tensors))
        })
        .collect::<Result<_>>()?;
    let model = Model::load(
        &Weights {
            index,
            shards,
            backend,
        },
        config,
    )?;
    eprintln!(
        "Dory 2.0 BF16 on {backend_name} loaded in {:.2} s",
        load_started.elapsed().as_secs_f64()
    );

    if let Some(generation) = generation {
        let mut stdout = io::stdout().lock();
        let result = generation.run(&model, &tokenizer, None, |piece| {
            write!(stdout, "{piece}")?;
            stdout.flush()?;
            Ok(())
        })?;
        writeln!(stdout)?;
        stdout.flush()?;
        eprintln!("{}", serde_json::to_string(&result.stats)?);
        Ok(())
    } else {
        server::serve(&model, &tokenizer, backend_name, port, server_loops)
    }
}
