//! `ftasr`: transcribe files or live audio from the command line.

use std::process::ExitCode;

fn main() -> ExitCode {
    ExitCode::from(faster_tinyasr::cli::run(std::env::args_os().skip(1)))
}
