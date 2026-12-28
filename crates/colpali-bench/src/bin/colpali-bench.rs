// SPDX-License-Identifier: Apache-2.0 OR MIT

use colpali_bench::{load_default_corpus, run_benchmark};
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output: Option<PathBuf> = None;
    let mut top_k = 5usize;
    let mut shortlist_m = 12usize;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" => {
                output = Some(PathBuf::from(args.next().ok_or("missing path after --output")?));
            }
            "--top-k" => {
                top_k = args.next().ok_or("missing value after --top-k")?.parse::<usize>()?;
            }
            "--shortlist" => {
                shortlist_m =
                    args.next().ok_or("missing value after --shortlist")?.parse::<usize>()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let corpus = load_default_corpus()?;
    let receipt = run_benchmark(&corpus, top_k, shortlist_m)?;
    let rendered = receipt.to_pretty_string();

    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, &rendered)?;
        eprintln!("wrote receipt to {}", path.display());
    } else {
        print!("{rendered}");
    }
    Ok(())
}
