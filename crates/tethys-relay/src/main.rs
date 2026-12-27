//! Lightweight standalone CLI binary for the Tethys QUIC room relay server.
//!
//! Run `tethys-relay --help` for configuration flags, or `tethys-relay --ephemeral-self-signed`
//! for a quick local/LAN development relay with an automatically generated TLS certificate.

#![deny(missing_docs)]

use std::env;
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use tethys_net::quic::{QuicCertPair, generate_self_signed_cert};
use tethys_net::relay_protocol::{
    MAX_DATAGRAM_BYTES, MAX_PEERS_PER_ROOM, MAX_RELIABLE_FRAME_BYTES,
};
use tethys_relay::{
    DEFAULT_IDLE_TIMEOUT_SECS, DEFAULT_MAX_INBOUND_BYTES_PER_SEC, DEFAULT_MAX_INBOUND_MSGS_PER_SEC,
    DEFAULT_MAX_OUTBOUND_BYTES_PER_PEER, DEFAULT_MAX_OUTBOUND_MSGS_PER_PEER,
    DEFAULT_MAX_PEERS_PER_ROOM, DEFAULT_MAX_ROOMS, DEFAULT_WRITE_TIMEOUT_MS, RelayConfig,
    RelayServer, cert_sha256_fingerprint,
};

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:7777";

struct CliOptions {
    bind: SocketAddr,
    max_rooms: usize,
    max_peers_per_room: u16,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    max_outbound_bytes_per_peer: usize,
    max_outbound_msgs_per_peer: usize,
    max_inbound_msgs_per_sec: u32,
    max_inbound_bytes_per_sec: usize,
    idle_timeout_secs: u64,
    write_timeout_ms: u64,
    cert_der: Option<PathBuf>,
    key_der: Option<PathBuf>,
    ephemeral_self_signed: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            bind: DEFAULT_BIND_ADDR
                .parse()
                .expect("default bind address is valid"),
            max_rooms: DEFAULT_MAX_ROOMS,
            max_peers_per_room: DEFAULT_MAX_PEERS_PER_ROOM,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
            max_reliable_bytes: MAX_RELIABLE_FRAME_BYTES,
            max_outbound_bytes_per_peer: DEFAULT_MAX_OUTBOUND_BYTES_PER_PEER,
            max_outbound_msgs_per_peer: DEFAULT_MAX_OUTBOUND_MSGS_PER_PEER,
            max_inbound_msgs_per_sec: DEFAULT_MAX_INBOUND_MSGS_PER_SEC,
            max_inbound_bytes_per_sec: DEFAULT_MAX_INBOUND_BYTES_PER_SEC,
            idle_timeout_secs: DEFAULT_IDLE_TIMEOUT_SECS,
            write_timeout_ms: DEFAULT_WRITE_TIMEOUT_MS,
            cert_der: None,
            key_der: None,
            ephemeral_self_signed: false,
        }
    }
}

enum ParseOutcome {
    Run(CliOptions),
    Help,
    Version,
}

fn print_help() {
    println!(
        "\
tethys-relay {version}
Lightweight QUIC room relay server for Tethys NAT traversal and frame forwarding.

USAGE:
    tethys-relay [OPTIONS] (--ephemeral-self-signed | --cert-der <PATH> --key-der <PATH>)

OPTIONS:
    --bind <ADDR>                          UDP bind address [default: {DEFAULT_BIND_ADDR}]
    --max-rooms <N>                        Maximum concurrent rooms [default: {DEFAULT_MAX_ROOMS}]
    --max-peers-per-room <N>               Max peers per room (1..={MAX_PEERS_PER_ROOM}) [default: {DEFAULT_MAX_PEERS_PER_ROOM}]
    --max-datagram-bytes <N>               Max datagram payload bytes [default: {MAX_DATAGRAM_BYTES}]
    --max-reliable-bytes <N>               Max reliable frame payload bytes [default: {MAX_RELIABLE_FRAME_BYTES}]
    --max-outbound-bytes-per-peer <N>      Outbound byte budget per peer [default: {DEFAULT_MAX_OUTBOUND_BYTES_PER_PEER}]
    --max-outbound-msgs-per-peer <N>       Outbound frame queue capacity per peer [default: {DEFAULT_MAX_OUTBOUND_MSGS_PER_PEER}]
    --max-inbound-msgs-per-sec <N>         Inbound message rate cap per peer [default: {DEFAULT_MAX_INBOUND_MSGS_PER_SEC}]
    --max-inbound-bytes-per-sec <N>        Inbound forwarded byte rate cap per peer (16 MiB/s) [default: {DEFAULT_MAX_INBOUND_BYTES_PER_SEC}]
    --idle-timeout-secs <N>                QUIC idle timeout in seconds [default: {DEFAULT_IDLE_TIMEOUT_SECS}]
    --write-timeout-ms <N>                 Per-frame outbound write timeout in ms [default: {DEFAULT_WRITE_TIMEOUT_MS}]
    --cert-der <PATH>                      Path to DER-encoded X.509 certificate
    --key-der <PATH>                       Path to DER-encoded PKCS#8 private key
    --ephemeral-self-signed                Generate an ephemeral self-signed dev/loopback cert
    -h, --help                             Print help information
    -V, --version                          Print version information",
        version = env!("CARGO_PKG_VERSION"),
    );
}

fn parse_args<I>(args: I) -> Result<ParseOutcome, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let mut opts = CliOptions::default();

    while let Some(arg) = iter.next() {
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k.to_owned(), Some(v.to_owned())),
            _ => (arg, None),
        };

        let mut take_val = |name: &str| -> Result<String, String> {
            match inline_val.clone() {
                Some(v) => Ok(v),
                None => iter
                    .next()
                    .ok_or_else(|| format!("missing value for {name}")),
            }
        };

        match flag.as_str() {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "-V" | "--version" => return Ok(ParseOutcome::Version),
            "--ephemeral-self-signed" => {
                if inline_val.is_some() {
                    return Err("--ephemeral-self-signed does not take a value".to_owned());
                }
                opts.ephemeral_self_signed = true;
            }
            "--bind" => {
                let raw = take_val("--bind")?;
                opts.bind = raw
                    .parse::<SocketAddr>()
                    .map_err(|err| format!("invalid --bind address '{raw}': {err}"))?;
            }
            "--max-rooms" => {
                let raw = take_val("--max-rooms")?;
                opts.max_rooms = parse_value("--max-rooms", &raw)?;
            }
            "--max-peers-per-room" => {
                let raw = take_val("--max-peers-per-room")?;
                let val: u16 = parse_value("--max-peers-per-room", &raw)?;
                if val == 0 || val > MAX_PEERS_PER_ROOM {
                    return Err(format!(
                        "--max-peers-per-room ({val}) must be in 1..={MAX_PEERS_PER_ROOM}"
                    ));
                }
                opts.max_peers_per_room = val;
            }
            "--max-datagram-bytes" => {
                let raw = take_val("--max-datagram-bytes")?;
                opts.max_datagram_bytes = parse_value("--max-datagram-bytes", &raw)?;
            }
            "--max-reliable-bytes" => {
                let raw = take_val("--max-reliable-bytes")?;
                opts.max_reliable_bytes = parse_value("--max-reliable-bytes", &raw)?;
            }
            "--max-outbound-bytes-per-peer" => {
                let raw = take_val("--max-outbound-bytes-per-peer")?;
                opts.max_outbound_bytes_per_peer =
                    parse_value("--max-outbound-bytes-per-peer", &raw)?;
            }
            "--max-outbound-msgs-per-peer" => {
                let raw = take_val("--max-outbound-msgs-per-peer")?;
                opts.max_outbound_msgs_per_peer =
                    parse_value("--max-outbound-msgs-per-peer", &raw)?;
            }
            "--max-inbound-msgs-per-sec" => {
                let raw = take_val("--max-inbound-msgs-per-sec")?;
                opts.max_inbound_msgs_per_sec = parse_value("--max-inbound-msgs-per-sec", &raw)?;
            }
            "--max-inbound-bytes-per-sec" => {
                let raw = take_val("--max-inbound-bytes-per-sec")?;
                opts.max_inbound_bytes_per_sec = parse_value("--max-inbound-bytes-per-sec", &raw)?;
            }
            "--idle-timeout-secs" => {
                let raw = take_val("--idle-timeout-secs")?;
                opts.idle_timeout_secs = parse_value("--idle-timeout-secs", &raw)?;
            }
            "--write-timeout-ms" => {
                let raw = take_val("--write-timeout-ms")?;
                opts.write_timeout_ms = parse_value("--write-timeout-ms", &raw)?;
            }
            "--cert-der" => {
                opts.cert_der = Some(PathBuf::from(take_val("--cert-der")?));
            }
            "--key-der" => {
                opts.key_der = Some(PathBuf::from(take_val("--key-der")?));
            }
            other => {
                return Err(format!("unknown argument '{other}' (use --help for usage)"));
            }
        }
    }

    if opts.ephemeral_self_signed && (opts.cert_der.is_some() || opts.key_der.is_some()) {
        return Err(
            "cannot combine --ephemeral-self-signed with --cert-der / --key-der".to_owned(),
        );
    }
    if !opts.ephemeral_self_signed {
        match (&opts.cert_der, &opts.key_der) {
            (Some(_), Some(_)) => {}
            (None, None) => {
                return Err(
                    "TLS credentials required: pass --cert-der <PATH> --key-der <PATH> or --ephemeral-self-signed"
                        .to_owned(),
                );
            }
            _ => {
                return Err("both --cert-der and --key-der must be provided together".to_owned());
            }
        }
    }

    Ok(ParseOutcome::Run(opts))
}

fn parse_value<T>(flag: &str, raw: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    raw.parse::<T>()
        .map_err(|err| format!("invalid {flag} value '{raw}': {err}"))
}

fn load_credentials(opts: &CliOptions) -> Result<QuicCertPair, String> {
    if opts.ephemeral_self_signed {
        let mut owned_sans = vec![
            "localhost".to_owned(),
            "127.0.0.1".to_owned(),
            "::1".to_owned(),
        ];
        let bind_ip = opts.bind.ip();
        if !bind_ip.is_unspecified() && !bind_ip.is_loopback() {
            let ip_str = match bind_ip {
                IpAddr::V4(v4) => v4.to_string(),
                IpAddr::V6(v6) => v6.to_string(),
            };
            owned_sans.push(ip_str);
        }
        let san_refs: Vec<&str> = owned_sans.iter().map(String::as_str).collect();
        let cert_pair = generate_self_signed_cert(&san_refs).map_err(|err| {
            format!("failed to generate ephemeral self-signed certificate: {err}")
        })?;
        let fingerprint = cert_sha256_fingerprint(&cert_pair.cert_der);
        println!("Generated ephemeral self-signed TLS certificate");
        println!("SHA-256 fingerprint: {fingerprint}");
        return Ok(cert_pair);
    }

    let cert_path = opts
        .cert_der
        .as_ref()
        .ok_or_else(|| "missing --cert-der path".to_owned())?;
    let key_path = opts
        .key_der
        .as_ref()
        .ok_or_else(|| "missing --key-der path".to_owned())?;

    let cert_der = fs::read(cert_path)
        .map_err(|err| format!("failed to read --cert-der '{}': {err}", cert_path.display()))?;
    let key_der = fs::read(key_path)
        .map_err(|err| format!("failed to read --key-der '{}': {err}", key_path.display()))?;
    Ok(QuicCertPair { cert_der, key_der })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let outcome = match parse_args(env::args().skip(1)) {
        Ok(outcome) => outcome,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    let opts = match outcome {
        ParseOutcome::Help => {
            print_help();
            return ExitCode::SUCCESS;
        }
        ParseOutcome::Version => {
            println!("tethys-relay {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        ParseOutcome::Run(opts) => opts,
    };

    let cert_pair = match load_credentials(&opts) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let mut config = RelayConfig::new(cert_pair);
    config.max_rooms = opts.max_rooms;
    config.max_peers_per_room = opts.max_peers_per_room;
    config.max_datagram_bytes = opts.max_datagram_bytes;
    config.max_reliable_bytes = opts.max_reliable_bytes;
    config.max_outbound_bytes_per_peer = opts.max_outbound_bytes_per_peer;
    config.max_outbound_msgs_per_peer = opts.max_outbound_msgs_per_peer;
    config.max_inbound_msgs_per_sec = opts.max_inbound_msgs_per_sec;
    config.max_inbound_bytes_per_sec = opts.max_inbound_bytes_per_sec;
    config.idle_timeout = Duration::from_secs(opts.idle_timeout_secs);
    config.write_timeout = Duration::from_millis(opts.write_timeout_ms);

    let server = match RelayServer::bind(opts.bind, config, tokio::runtime::Handle::current()) {
        Ok(server) => server,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "tethys-relay listening on {} (max_rooms={}, max_peers_per_room={})",
        server.local_addr(),
        opts.max_rooms,
        opts.max_peers_per_room
    );

    match tokio::signal::ctrl_c().await {
        Ok(()) => {
            println!("Shutting down tethys-relay...");
            server.shutdown().await;
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: failed to listen for Ctrl-C signal: {err}");
            server.shutdown().await;
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_all_flags_and_defaults() {
        let parsed = parse_args([
            "--bind".to_owned(),
            "0.0.0.0:9000".to_owned(),
            "--max-rooms=128".to_owned(),
            "--max-peers-per-room".to_owned(),
            "32".to_owned(),
            "--max-datagram-bytes".to_owned(),
            "1000".to_owned(),
            "--max-reliable-bytes".to_owned(),
            "65536".to_owned(),
            "--max-outbound-bytes-per-peer".to_owned(),
            "524288".to_owned(),
            "--max-outbound-msgs-per-peer".to_owned(),
            "64".to_owned(),
            "--max-inbound-msgs-per-sec".to_owned(),
            "500".to_owned(),
            "--max-inbound-bytes-per-sec".to_owned(),
            "1048576".to_owned(),
            "--idle-timeout-secs".to_owned(),
            "15".to_owned(),
            "--write-timeout-ms".to_owned(),
            "750".to_owned(),
            "--ephemeral-self-signed".to_owned(),
        ])
        .expect("valid flags");

        let ParseOutcome::Run(opts) = parsed else {
            panic!("expected Run outcome");
        };
        assert_eq!(opts.bind, "0.0.0.0:9000".parse::<SocketAddr>().unwrap());
        assert_eq!(opts.max_rooms, 128);
        assert_eq!(opts.max_peers_per_room, 32);
        assert_eq!(opts.max_datagram_bytes, 1000);
        assert_eq!(opts.max_reliable_bytes, 65536);
        assert_eq!(opts.max_outbound_bytes_per_peer, 524288);
        assert_eq!(opts.max_outbound_msgs_per_peer, 64);
        assert_eq!(opts.max_inbound_msgs_per_sec, 500);
        assert_eq!(opts.max_inbound_bytes_per_sec, 1_048_576);
        assert_eq!(opts.idle_timeout_secs, 15);
        assert_eq!(opts.write_timeout_ms, 750);
        assert!(opts.ephemeral_self_signed);
    }

    #[test]
    fn cli_defaults_match_relay_defaults() {
        let opts = CliOptions::default();
        assert_eq!(
            opts.max_inbound_bytes_per_sec,
            DEFAULT_MAX_INBOUND_BYTES_PER_SEC
        );
        assert_eq!(opts.max_inbound_bytes_per_sec, 16 * 1024 * 1024);
    }

    #[test]
    fn cli_rejects_missing_or_conflicting_tls_args() {
        assert!(parse_args([]).is_err());
        assert!(parse_args(["--cert-der".to_owned(), "a.der".to_owned()]).is_err());
        assert!(
            parse_args([
                "--ephemeral-self-signed".to_owned(),
                "--cert-der".to_owned(),
                "a.der".to_owned(),
                "--key-der".to_owned(),
                "b.der".to_owned(),
            ])
            .is_err()
        );
    }
}
