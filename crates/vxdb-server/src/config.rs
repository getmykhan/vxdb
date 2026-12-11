use std::path::PathBuf;

use clap::Parser;

#[derive(Parser, Debug)]
#[command(name = "vxdb-server", about = "vxdb HTTP server")]
pub struct Config {
    #[arg(long, default_value = "0.0.0.0", env = "VXDB_HOST")]
    pub host: String,

    #[arg(long, default_value_t = 8080, env = "VXDB_PORT")]
    pub port: u16,

    /// Keep collections in this directory, in the same files as the Python
    /// `vxdb.Database(path=...)`. Omit it to keep everything in memory.
    #[arg(long, env = "VXDB_PATH")]
    pub path: Option<PathBuf>,
}

impl Config {
    pub fn addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}
