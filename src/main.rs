use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use std::io::{self, BufRead};
use std::net::Ipv4Addr;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc;
use tracing_subscriber::EnvFilter;
use xstream::auth::AuthClient;
use xstream::awdl::{
    PromptOutcome, install_sudoers_rule, is_authorized, maybe_prompt_first_run_setup,
    print_status_summary, remove_sudoers_rule,
};
use xstream::config::{
    default_config_path, default_token_path, load_app_config, load_tokens, save_app_config,
};
use xstream::diagnose::run_diagnose;
use xstream::play::{BootModePreference, PlayOptions, ReconnectContext, run_playable_client};
use xstream::protocol::input::GamepadButtons;
use xstream::render::PresentModePref;
use xstream::render::gui_prompt::{run_graphical_device_login, show_graphical_error};
use xstream::webrtc::lan::discover_local_ipv4_interfaces;
use xstream::webrtc::{InputCommand, SessionRunConfig, run_headless_session};
use xstream::xcloud::XCloudCatalogClient;
use xstream::xhome::wake::{ping_xbox_udp, wake_console};
use xstream::xhome::{RemoteConsole, ResolutionProfile, XHomeClient};

#[derive(Debug, Parser)]
#[command(
    name = "xstream",
    version,
    about = "Down-to-the-metal native Linux/SteamOS & macOS Xbox Remote Play (xHome) client.\nRun with no arguments to launch directly into fullscreen play using ~/.config/xstream/config.json."
)]
struct Cli {
    /// Custom path to token cache JSON (default: OS config dir / xstream/tokens.json)
    #[arg(long, global = true)]
    tokens: Option<PathBuf>,

    /// Preferred xHome region name (optional; defaults to Microsoft's default region)
    #[arg(long, global = true)]
    region: Option<String>,

    /// Enable verbose debug logging
    #[arg(short, long, global = true)]
    verbose: bool,

    /// Write a detailed session flight-recorder log (xstream_session_latest.log) next to the AppImage
    #[arg(long, global = true)]
    log: bool,

    /// Force synchronous CPU `vaSyncSurface()` instead of GPU-to-GPU DMA-BUF sync_file overlap (Linux A/B fallback)
    #[arg(long, global = true)]
    cpu_vasync: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliResolution {
    #[value(name = "1080p")]
    P1080,
    #[value(name = "1440p")]
    P1440,
}

impl From<CliResolution> for ResolutionProfile {
    fn from(value: CliResolution) -> Self {
        match value {
            CliResolution::P1080 => ResolutionProfile::P1080,
            CliResolution::P1440 => ResolutionProfile::P1440,
        }
    }
}

impl CliResolution {
    fn parse_str(s: &str) -> ResolutionProfile {
        if s.eq_ignore_ascii_case("1080p") {
            ResolutionProfile::P1080
        } else {
            ResolutionProfile::P1440
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPresentMode {
    Fifo,
    Mailbox,
    Immediate,
}

impl From<CliPresentMode> for PresentModePref {
    fn from(value: CliPresentMode) -> Self {
        match value {
            CliPresentMode::Fifo => PresentModePref::Fifo,
            CliPresentMode::Mailbox => PresentModePref::Mailbox,
            CliPresentMode::Immediate => PresentModePref::Immediate,
        }
    }
}

impl CliPresentMode {
    fn parse_str(s: &str) -> PresentModePref {
        if s.eq_ignore_ascii_case("immediate") {
            PresentModePref::Immediate
        } else if s.eq_ignore_ascii_case("fifo") {
            PresentModePref::Fifo
        } else {
            PresentModePref::Mailbox
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Sign in with Microsoft OAuth Device Code flow and cache xHome tokens locally (0600)
    Login {
        /// Force fresh login even if valid cached tokens exist
        #[arg(long)]
        force: bool,
    },

    /// List all paired Xbox consoles available for Remote Play (/v6/servers/home)
    Consoles,

    /// Probe Xbox Cloud Gaming access (Game Pass or Free-to-Play) and list playable cloud titles
    CloudTitles,

    /// View or save persistent defaults in ~/.config/xstream/config.json (used for 1-click AppImage launch)
    Config {
        /// Default Xbox console name or serverId
        #[arg(long)]
        console: Option<String>,

        /// Default stream resolution (1440p or 1080p)
        #[arg(long, value_enum)]
        resolution: Option<CliResolution>,

        /// Default bitrate ceiling in kbps
        #[arg(long)]
        bitrate_kbps: Option<u32>,

        /// Default Wake-on-Xbox LAN IPv4 address (e.g. 192.168.1.50)
        #[arg(long)]
        wake_ip: Option<Ipv4Addr>,

        /// Default present mode (`mailbox` tear-free lowest latency, `fifo`, or `immediate`)
        #[arg(long, value_enum)]
        present_mode: Option<CliPresentMode>,

        /// Start in fullscreen by default (`true` or `false`)
        #[arg(long)]
        fullscreen: Option<bool>,

        /// Show on-screen telemetry HUD on startup (`true` or `false`)
        #[arg(long)]
        hud: Option<bool>,

        /// Enforce Strict LAN mode (`true` or `false`)
        #[arg(long)]
        strict_lan: Option<bool>,

        /// Analog stick deadzone (0.0 to 0.45)
        #[arg(long)]
        deadzone: Option<f32>,

        /// Rumble / haptics strength multiplier (0.0 to 3.0; default 2.2 on Steam Deck)
        #[arg(long)]
        rumble_gain: Option<f32>,

        /// Stream audio volume boost multiplier (0.0 to 3.0; default 1.75 on Steam Deck, soft-limited)
        #[arg(long)]
        audio_gain: Option<f32>,

        /// macOS only: automatically suppress AWDL (`awdl0`) while xStream's window is focused (`true` or `false`)
        #[arg(long)]
        suppress_awdl: Option<bool>,
    },

    /// macOS only: one-time setup for focus-aware AWDL (`awdl0`) Wi-Fi hitch suppression (zero prompts afterwards)
    SetupAwdl {
        /// Only display current macOS AWDL authorization & interface status without modifying anything
        #[arg(long)]
        status: bool,
    },

    /// macOS only: uninstall the scoped AWDL sudoers rule and restore `awdl0`
    RemoveAwdl,

    /// Send proprietary Wake-on-Xbox UDP port 5050 packets to wake a sleeping console on LAN
    Wake {
        /// Local LAN IPv4 address of the Xbox console
        #[arg(long)]
        ip: Ipv4Addr,

        /// Xbox Live Device ID / Server ID (from `xstream consoles`)
        #[arg(long)]
        live_id: String,

        /// Number of wake packets to send
        #[arg(long, default_value_t = 5)]
        attempts: usize,
    },

    /// Phase 0 diagnostic: inspect local IPv4 LAN interfaces and measure direct UDP 5050 RTT/jitter to Xbox
    LanCheck {
        /// Optional Xbox LAN IPv4 address to probe over UDP port 5050
        #[arg(long)]
        ip: Option<Ipv4Addr>,

        /// Number of UDP discovery pings to send when --ip is specified
        #[arg(long, default_value_t = 40)]
        count: usize,

        /// Milliseconds between UDP probes
        #[arg(long, default_value_t = 50)]
        interval_ms: u64,
    },

    /// Full Steam Deck / LAN optimization audit: UDP 5050 latency spikes, Wi-Fi power-save/band, VA-API & PipeWire checks
    Diagnose {
        /// Xbox LAN IPv4 address (defaults to saved `wake_ip` in config.json if omitted)
        #[arg(long)]
        ip: Option<Ipv4Addr>,

        /// Number of UDP 5050 probes to run (default: 100 = 5 seconds)
        #[arg(long, default_value_t = 100)]
        count: usize,

        /// Milliseconds between UDP probes
        #[arg(long, default_value_t = 50)]
        interval_ms: u64,
    },

    /// Launch the playable low-latency native Xbox Remote Play client (HW video + Opus audio + gamepad/rumble + HUD)
    Play {
        /// Target console name or serverId (defaults to saved config or first paired console)
        #[arg(long)]
        console: Option<String>,

        /// Target stream resolution profile advertised to Xbox
        #[arg(long, value_enum)]
        resolution: Option<CliResolution>,

        /// Video bitrate ceiling injected into SDP Offer (kbps)
        #[arg(long)]
        bitrate_kbps: Option<u32>,

        /// Refuse TURN relay candidates so latency can never silently degrade to relayed routing
        #[arg(long)]
        strict_lan: Option<bool>,

        /// Pin a specific local IPv4 interface address for UDP + ICE host candidates
        #[arg(long)]
        bind_ip: Option<Ipv4Addr>,

        /// Optional Xbox LAN IP to send Wake-on-Xbox packets to before connecting
        #[arg(long)]
        wake_ip: Option<Ipv4Addr>,

        /// Locale sent in session settings
        #[arg(long)]
        locale: Option<String>,

        /// Presentation pacing mode: `mailbox` (tear-free lowest latency), `fifo`, or `immediate`
        #[arg(long, value_enum)]
        present_mode: Option<CliPresentMode>,

        /// Start in borderless desktop fullscreen mode
        #[arg(long)]
        fullscreen: bool,

        /// Start with the on-screen telemetry HUD visible (can also toggle anytime with View+Menu or F3)
        #[arg(long)]
        hud: bool,

        /// Disable audio playback
        #[arg(long)]
        no_audio: bool,

        /// Stream audio volume boost multiplier (0.0 to 3.0; default 1.75 on Steam Deck, soft-limited)
        #[arg(long)]
        audio_gain: Option<f32>,

        /// Analog stick radial deadzone (0.0 to 0.45)
        #[arg(long)]
        deadzone: Option<f32>,

        /// Rumble / haptics strength multiplier (0.0 to 3.0; default 1.6 on Steam Deck)
        #[arg(long)]
        rumble_gain: Option<f32>,

        /// Linux DRM render node for VA-API hardware decode (default: /dev/dri/renderD128)
        #[arg(long)]
        drm_node: Option<String>,

        /// Fail hard instead of falling back to software CPU H.264 decode if HW init fails
        #[arg(long)]
        strict_hw_decode: bool,

        /// Force SDL2 presenter on Linux instead of Vulkan Zero-Copy DMA-BUF
        #[arg(long)]
        force_sdl: bool,

        /// Disable adaptive first-packet micro-pacing (present every decoded frame raw at 0 ms)
        #[arg(long)]
        raw_pacing: bool,

        /// Disable automatic home-LAN 1440p anti-downscale floor & recovery nudges
        #[arg(long)]
        no_lock_resolution: bool,

        /// Experimental Direct-LAN mode: replace sender TWCC with client-controlled REMB lock
        #[arg(long)]
        remb_lock: bool,

        /// macOS only: disable automatic focus-aware AWDL (`awdl0`) Wi-Fi hitch suppression for this session
        #[arg(long)]
        no_awdl_suppress: bool,

        /// Skip BIOS boot selector and launch straight into Remote Play on your Xbox
        #[arg(long, conflicts_with_all = ["cloud", "boot_menu"])]
        xbox: bool,

        /// Skip BIOS boot selector and launch straight into the Xbox Cloud Gaming library UI
        #[arg(long, conflicts_with_all = ["xbox", "boot_menu"])]
        cloud: bool,

        /// Always show the 3-option BIOS boot selector even if Always Remote Play was stamped
        #[arg(long, conflicts_with_all = ["xbox", "cloud"])]
        boot_menu: bool,
    },

    /// Connect headlessly via str0m Sans-I/O WebRTC, verify direct LAN ICE + RTP stats, and optionally inject gamepad input
    Connect {
        /// Target console name or serverId (defaults to first paired console if omitted)
        #[arg(long)]
        console: Option<String>,

        /// Target stream resolution profile advertised to Xbox
        #[arg(long, value_enum, default_value_t = CliResolution::P1440)]
        resolution: CliResolution,

        /// Video bitrate ceiling injected into SDP Offer (kbps)
        #[arg(long, default_value_t = 30_000)]
        bitrate_kbps: u32,

        /// Refuse TURN relay candidates so latency can never silently degrade to relayed routing
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        strict_lan: bool,

        /// Pin a specific local IPv4 interface address for UDP + ICE host candidates
        #[arg(long)]
        bind_ip: Option<Ipv4Addr>,

        /// Optional Xbox LAN IP to send Wake-on-Xbox packets to before connecting
        #[arg(long)]
        wake_ip: Option<Ipv4Addr>,

        /// Locale sent in session settings
        #[arg(long, default_value = "en-US")]
        locale: String,

        /// Automatically disconnect after N seconds (omit to run until Ctrl+C)
        #[arg(long)]
        duration: Option<u64>,

        /// Automatically tap an Xbox button once the input channel opens (e.g. dpad-right, a, b, nexus)
        #[arg(long)]
        test_input: Option<String>,

        /// Interactive terminal input mode (type commands like `right`, `left`, `up`, `down`, `a`, `b`, `nexus`, `k`, `q`)
        #[arg(long)]
        interactive: bool,
    },
}

fn main() -> Result<()> {
    // Use aws-lc-rs (AES-NI / AVX2) for reqwest HTTPS too so the binary carries only one crypto stack.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let cli = Cli::parse();

    let default_level = if cli.verbose {
        "xstream=debug,str0m=info"
    } else {
        "xstream=info,str0m=warn"
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();

    let token_path = match cli.tokens {
        Some(p) => p,
        None => default_token_path()?,
    };
    let config_path = default_config_path()?;
    let app_cfg = load_app_config(&config_path)?;

    // Single-threaded current_thread runtime: eliminates 8 idle Tokio worker threads on Steam Deck
    // and keeps epoll, timers, and str0m all pinned to the same PR_SET_TIMERSLACK=1 network thread.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("Failed to create Tokio runtime")?;

    // Zero-arg launch (e.g. double-clicking xstream-x86_64.AppImage in Steam Gaming Mode)
    // automatically launches `play` using saved preferences from `~/.config/xstream/config.json`.
    let is_gui_launch = cli.command.is_none() || matches!(cli.command, Some(Commands::Play { .. }));
    let command = cli.command.unwrap_or(Commands::Play {
        console: None,
        resolution: None,
        bitrate_kbps: None,
        strict_lan: None,
        bind_ip: None,
        wake_ip: None,
        locale: None,
        present_mode: None,
        fullscreen: app_cfg.fullscreen,
        hud: app_cfg.show_hud,
        no_audio: !app_cfg.enable_audio,
        audio_gain: None,
        deadzone: None,
        rumble_gain: None,
        drm_node: None,
        strict_hw_decode: false,
        force_sdl: false,
        raw_pacing: false,
        no_lock_resolution: false,
        remb_lock: false,
        no_awdl_suppress: false,
        xbox: false,
        cloud: false,
        boot_menu: false,
    });

    match command {
        Commands::Login { force } => rt.block_on(async {
            if !force
                && let Some(existing) = load_tokens(&token_path)?
                && existing.is_xhome_valid()
            {
                println!(
                    "Already signed in with valid cached xHome token at {}.",
                    token_path.display()
                );
                println!("Use `xstream login --force` to re-authenticate.");
                return Ok(());
            }

            let auth = AuthClient::new()?;
            let store = auth.interactive_device_login(&token_path).await?;
            println!(
                "Sign-in successful! Cached tokens at {}",
                token_path.display()
            );
            println!("Available xHome regions:");
            for r in &store.xhome_regions {
                let def = if r.is_default { " (default)" } else { "" };
                println!("  - {:<16} {}{def}", r.name, r.base_uri);
            }
            Ok(())
        }),

        Commands::Config {
            console,
            resolution,
            bitrate_kbps,
            wake_ip,
            present_mode,
            fullscreen,
            hud,
            strict_lan,
            deadzone,
            rumble_gain,
            audio_gain,
            suppress_awdl,
        } => {
            let mut updated = app_cfg;
            let mut changed = false;
            if let Some(c) = console {
                updated.console = Some(c);
                changed = true;
            }
            if let Some(r) = resolution {
                let p: ResolutionProfile = r.into();
                updated.resolution = p.label().to_string();
                changed = true;
            }
            if let Some(b) = bitrate_kbps {
                updated.bitrate_kbps = b;
                changed = true;
            }
            if let Some(ip) = wake_ip {
                updated.wake_ip = Some(ip);
                changed = true;
            }
            if let Some(pm) = present_mode {
                let p: PresentModePref = pm.into();
                updated.present_mode = p.label().to_string();
                changed = true;
            }
            if let Some(fs) = fullscreen {
                updated.fullscreen = fs;
                changed = true;
            }
            if let Some(h) = hud {
                updated.show_hud = h;
                changed = true;
            }
            if let Some(sl) = strict_lan {
                updated.strict_lan = sl;
                changed = true;
            }
            if let Some(dz) = deadzone {
                updated.deadzone = dz.clamp(0.0, 0.45);
                changed = true;
            }
            if let Some(rg) = rumble_gain {
                updated.rumble_gain = rg.clamp(0.0, 3.0);
                changed = true;
            }
            if let Some(ag) = audio_gain {
                updated.audio_gain = ag.clamp(0.0, 3.0);
                changed = true;
            }
            if let Some(awdl) = suppress_awdl {
                updated.suppress_awdl = awdl;
                if awdl {
                    updated.awdl_prompt_dismissed = false;
                }
                changed = true;
            }
            if changed {
                save_app_config(&config_path, &updated)?;
                println!("Saved configuration to {}:", config_path.display());
            } else {
                println!("Current configuration ({}):", config_path.display());
            }
            println!("{}", serde_json::to_string_pretty(&updated)?);
            Ok(())
        }

        Commands::SetupAwdl { status } => {
            if status {
                print_status_summary();
                return Ok(());
            }
            if is_authorized() {
                println!("macOS AWDL stutter suppression is already configured!");
                print_status_summary();
                return Ok(());
            }
            println!("Installing one-time scoped sudoers rule for focus-aware AWDL suppression...");
            println!("  Permits ONLY: /sbin/ifconfig awdl0 down  and  /sbin/ifconfig awdl0 up");
            let installed = install_sudoers_rule(false)?;
            if installed {
                let mut updated = app_cfg;
                updated.suppress_awdl = true;
                updated.awdl_prompt_dismissed = false;
                let _ = save_app_config(&config_path, &updated);
                println!("Done! xStream will now silence awdl0 only while focused and restore it on Cmd+Tab or exit.");
                print_status_summary();
            } else {
                println!("Setup cancelled.");
            }
            Ok(())
        }

        Commands::RemoveAwdl => {
            println!("Removing scoped AWDL sudoers rule and restoring awdl0...");
            let removed = remove_sudoers_rule(false)?;
            if removed {
                println!("Removed /etc/sudoers.d/xstream-awdl and restored awdl0.");
                print_status_summary();
            } else {
                println!("Removal cancelled.");
            }
            Ok(())
        }

        Commands::Consoles => rt.block_on(async {
            let auth = AuthClient::new()?;
            let creds = auth
                .ensure_xhome_credentials(&token_path, cli.region.as_deref())
                .await?;
            let xhome = XHomeClient::new(
                creds.base_uri.clone(),
                creds.gs_token.clone(),
                ResolutionProfile::P1440,
            )?;
            let consoles = xhome.list_consoles().await?;

            println!(
                "Paired Xbox consoles (region={} @ {}):",
                creds.region_name, creds.base_uri
            );
            if consoles.is_empty() {
                println!(
                    "  (none found — ensure Remote Play is enabled in Xbox Settings > Devices & connections > Remote features)"
                );
            } else {
                println!(
                    "  {:<24} {:<18} {:<16} {:<18} WARNINGS",
                    "NAME", "SERVER ID", "TYPE", "POWER"
                );
                for c in &consoles {
                    let mut warns = Vec::new();
                    if c.wireless_warning {
                        warns.push("wireless");
                    }
                    if c.out_of_home_warning {
                        warns.push("out-of-home");
                    }
                    let warn_str = if warns.is_empty() {
                        "-".to_string()
                    } else {
                        warns.join(",")
                    };
                    println!(
                        "  {:<24} {:<18} {:<16} {:<18} {}",
                        c.device_name, c.server_id, c.console_type, c.power_state, warn_str
                    );
                }
            }
            Ok(())
        }),

        Commands::Wake {
            ip,
            live_id,
            attempts,
        } => rt.block_on(async {
            let awake = wake_console(ip, &live_id, attempts, Duration::from_millis(500)).await?;
            if awake {
                println!("Xbox at {ip} responded to discovery ping (awake and reachable on LAN!).");
            } else {
                println!(
                    "Sent {attempts} Wake-on-Xbox packets to {ip}:5050, but did not receive a discovery ping reply yet."
                );
                println!(
                    "Note: Ensure your Xbox Power Options are set to Sleep (not Shutdown/Energy Saver)."
                );
            }
            Ok(())
        }),

        Commands::LanCheck {
            ip,
            count,
            interval_ms,
        } => rt.block_on(async {
            let ifaces = discover_local_ipv4_interfaces()?;
            println!("=== Local IPv4 Interfaces (ICE Host Candidate Order) ===");
            for (idx, iface) in ifaces.iter().enumerate() {
                let match_note = ip
                    .map(|target| {
                        if iface.same_subnet(target) {
                            " <-- SAME SUBNET AS XBOX"
                        } else {
                            ""
                        }
                    })
                    .unwrap_or("");
                println!(
                    "  {}. {:<10} {:<15} mask={:<15} rfc1918={:<5} virtual={:<5}{match_note}",
                    idx + 1,
                    iface.name,
                    iface.ip,
                    iface.netmask,
                    iface.is_rfc1918,
                    iface.is_likely_virtual
                );
            }

            if let Some(xbox_ip) = ip {
                println!();
                println!(
                    "=== Probing Xbox UDP Port 5050 ({xbox_ip}, {count} packets @ {interval_ms}ms) ==="
                );
                let summary =
                    ping_xbox_udp(xbox_ip, count, Duration::from_millis(interval_ms)).await?;
                let loss_pct = if summary.sent > 0 {
                    ((summary.sent - summary.received) as f64 / summary.sent as f64) * 100.0
                } else {
                    0.0
                };
                println!(
                    "Received: {}/{} (loss {:.1}%)",
                    summary.received, summary.sent, loss_pct
                );
                if summary.received > 0 {
                    println!(
                        "RTT:      min={:.2}ms  avg={:.2}ms  p95={:.2}ms  max={:.2}ms",
                        summary.min_ms, summary.avg_ms, summary.p95_ms, summary.max_ms
                    );
                    println!(
                        "Jitter:   avg={:.2}ms  spikes(>15ms)={}",
                        summary.jitter_ms, summary.spikes_over_15ms
                    );
                    if summary.spikes_over_15ms > 0 || summary.max_ms > 20.0 {
                        println!();
                        println!("DIAGNOSTIC HINT: Detected Wi-Fi/LAN latency spikes (>15ms)!");
                        println!(
                            "  - On your 5GHz Wi-Fi router: switch channel width from 160MHz -> 80MHz (non-DFS Ch 36-48)"
                        );
                        println!(
                            "  - Disable Airtime Fairness, Smart Connect, and Adaptive QoS on that SSID"
                        );
                        println!(
                            "  - Turn OFF SteamOS Developer > Enable Wi-Fi Power Management"
                        );
                    } else {
                        println!();
                        println!("PASS: Rock-solid LAN UDP path to Xbox (<15ms, low jitter)!");
                    }
                } else {
                    println!(
                        "No UDP 5050 replies received. Make sure the Xbox is awake (or in Sleep mode) and on the same subnet (no AP/client isolation)."
                    );
                }
            }
            Ok(())
        }),

        Commands::Diagnose {
            ip,
            count,
            interval_ms,
        } => {
            let target_ip = ip.or(app_cfg.wake_ip);
            rt.block_on(run_diagnose(target_ip, count, interval_ms))
        }

        Commands::CloudTitles => rt.block_on(async {
            let auth = AuthClient::new()?;
            let caps = auth
                .probe_boot_capabilities(&token_path, cli.region.as_deref(), true)
                .await?;
            let Some(xcloud) = caps.xcloud else {
                println!("No Xbox Cloud Gaming entitlement found on this account/region.");
                return Ok(());
            };
            println!(
                "=== Xbox Cloud Gaming ({} | Region: {} | Market: {}) ===",
                xcloud.tier.label(),
                xcloud.region_name,
                xcloud.market
            );
            if let Some(gtg) = &xcloud.gamertag {
                println!("Gamertag: {gtg}");
            }
            let catalog_client = XCloudCatalogClient::new()?;
            let catalog = catalog_client
                .fetch_catalog(&xcloud, &app_cfg.locale)
                .await?;
            println!(
                "Playable now: {} title(s) | Total catalog: {} title(s)",
                catalog.playable_now.len(),
                catalog.all_games.len()
            );
            for (idx, g) in catalog.playable_now.iter().take(25).enumerate() {
                let art = if g.poster_url.is_some() { "poster=OK" } else { "poster=none" };
                let hero = if g.hero_url.is_some() { "hero=OK" } else { "hero=none" };
                println!(
                    "  {:2}. {:<36} titleId={:<24} pid={} ({art}, {hero})",
                    idx + 1,
                    g.title,
                    g.title_id,
                    g.product_id
                );
            }
            Ok(())
        }),

        Commands::Play {
            console,
            resolution,
            bitrate_kbps,
            strict_lan,
            bind_ip,
            wake_ip,
            locale,
            present_mode,
            fullscreen,
            hud,
            no_audio,
            audio_gain,
            deadzone,
            rumble_gain,
            drm_node,
            strict_hw_decode,
            force_sdl,
            raw_pacing,
            no_lock_resolution,
            remb_lock,
            no_awdl_suppress,
            xbox,
            cloud,
            boot_menu,
        } => {
            let res_profile = resolution
                .map(ResolutionProfile::from)
                .unwrap_or_else(|| CliResolution::parse_str(&app_cfg.resolution));
            let pm = present_mode
                .map(PresentModePref::from)
                .unwrap_or_else(|| CliPresentMode::parse_str(&app_cfg.present_mode));
            let eff_console = console.or(app_cfg.console.clone());
            let eff_wake_ip = wake_ip.or(app_cfg.wake_ip);
            let eff_bind_ip = bind_ip.or(app_cfg.bind_ip);
            let eff_bitrate = bitrate_kbps.unwrap_or(app_cfg.bitrate_kbps);
            let eff_strict_lan = strict_lan.unwrap_or(app_cfg.strict_lan);
            let eff_locale = locale.unwrap_or_else(|| app_cfg.locale.clone());
            let eff_audio_gain = audio_gain.unwrap_or(app_cfg.audio_gain);
            let eff_deadzone = deadzone.unwrap_or(app_cfg.deadzone);
            let eff_rumble_gain = rumble_gain.unwrap_or(app_cfg.rumble_gain);
            let eff_drm = drm_node.or(app_cfg.drm_node.clone());
            let eff_fullscreen = fullscreen || app_cfg.fullscreen;
            let eff_hud = hud || app_cfg.show_hud;
            let eff_suppress_awdl = !no_awdl_suppress && app_cfg.suppress_awdl;

            if is_gui_launch
                && eff_suppress_awdl
                && maybe_prompt_first_run_setup(eff_suppress_awdl, app_cfg.awdl_prompt_dismissed)
                    == PromptOutcome::DontAskAgain
            {
                let mut updated = app_cfg.clone();
                updated.awdl_prompt_dismissed = true;
                let _ = save_app_config(&config_path, &updated);
            }

            let play_result: Result<()> = (|| {
                // First-run graphical Microsoft Device Code sign-in (works in Steam Deck Gaming Mode!)
                if load_tokens(&token_path)?.is_none() {
                    let _ = run_graphical_device_login(&rt, token_path.clone(), eff_fullscreen)?;
                }

                // Open the Vulkan/SDL window IMMEDIATELY with the retro BIOS boot terminal while
                // auth refresh, console discovery, Wake-on-Xbox, and WebRTC signaling run live.
                let boot_mode = if xbox {
                    BootModePreference::ForceXbox
                } else if cloud {
                    BootModePreference::ForceCloud
                } else if boot_menu {
                    BootModePreference::ForceBootMenu
                } else {
                    BootModePreference::Auto
                };
                let initial_label = eff_console.clone().unwrap_or_else(|| "Xbox".into());
                let opts = PlayOptions {
                    session: SessionRunConfig {
                        server_id: String::new(),
                        cloud_title_id: None,
                        fallback_regions: Vec::new(),
                        msa_refresh_token: None,
                        console_name: initial_label,
                        resolution: res_profile,
                        max_video_bitrate_kbps: eff_bitrate,
                        strict_lan: eff_strict_lan,
                        lock_resolution: !no_lock_resolution,
                        remb_lock,
                        is_home_lan_hint: eff_strict_lan,
                        bind_ip: eff_bind_ip,
                        locale: eff_locale,
                        duration: None,
                        test_button: None,
                        interactive: false,
                        quiet_live_stdout: true,
                    },
                    boot_mode,
                    present_mode: pm,
                    fullscreen: eff_fullscreen,
                    show_hud: eff_hud,
                    enable_audio: !no_audio && app_cfg.enable_audio,
                    audio_gain: eff_audio_gain,
                    deadzone: eff_deadzone,
                    rumble_gain: eff_rumble_gain,
                    drm_render_node: eff_drm,
                    allow_sw_decode: !strict_hw_decode,
                    force_sdl_presenter: force_sdl,
                    cpu_vasync: cli.cpu_vasync,
                    raw_pacing,
                    suppress_awdl: eff_suppress_awdl,
                    enable_session_log: cli.log,
                    reconnect: ReconnectContext {
                        token_path: token_path.clone(),
                        region: cli.region.clone(),
                        console_query: eff_console,
                        wake_ip: eff_wake_ip,
                    },
                };

                run_playable_client(rt, opts)
            })();

            if let Err(err) = play_result {
                let err_text = format!("{err:#}");
                eprintln!("[ERROR] {err_text}");
                if is_gui_launch {
                    show_graphical_error(
                        "XSTREAM ERROR",
                        &err_text,
                        "CHECK LOG: ~/.config/xstream/xstream.log",
                        eff_fullscreen,
                    );
                }
                return Err(err);
            }
            Ok(())
        }

        Commands::Connect {
            console,
            resolution,
            bitrate_kbps,
            strict_lan,
            bind_ip,
            wake_ip,
            locale,
            duration,
            test_input,
            interactive,
        } => rt.block_on(async {
            let test_button = match test_input {
                Some(name) => Some(GamepadButtons::parse_name(&name)?),
                None => None,
            };

            let res_profile: ResolutionProfile = resolution.into();
            let (xhome, chosen) = resolve_client_and_console(
                &token_path,
                cli.region.as_deref(),
                res_profile,
                console.as_deref(),
                wake_ip,
                false,
            )
            .await?;

            let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

            if interactive {
                println!(
                    "[INTERACTIVE] Type a command + Enter: up, down, left, right, a, b, x, y, nexus, menu, view, lb, rb, s (stats), k (keyframe), q (quit)"
                );
                std::thread::spawn(move || {
                    let stdin = io::stdin();
                    for line in stdin.lock().lines().map_while(Result::ok) {
                        let trimmed = line.trim().to_ascii_lowercase();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let cmd = match trimmed.as_str() {
                            "q" | "quit" | "exit" => InputCommand::Quit,
                            "k" | "keyframe" => InputCommand::RequestKeyframe,
                            "s" | "stats" => InputCommand::PrintStats,
                            other => match GamepadButtons::parse_name(other) {
                                Ok(buttons) => InputCommand::TapButton {
                                    buttons,
                                    hold_ms: 120,
                                },
                                Err(e) => {
                                    eprintln!("[INTERACTIVE] {e}");
                                    continue;
                                }
                            },
                        };
                        if cmd_tx.send(cmd).is_err() {
                            break;
                        }
                    }
                });
            }

            let run_cfg = SessionRunConfig {
                server_id: chosen.server_id,
                cloud_title_id: None,
                fallback_regions: Vec::new(),
                msa_refresh_token: None,
                console_name: chosen.device_name,
                resolution: res_profile,
                max_video_bitrate_kbps: bitrate_kbps,
                strict_lan,
                lock_resolution: true,
                remb_lock: false,
                is_home_lan_hint: !chosen.out_of_home_warning,
                bind_ip,
                locale,
                duration: duration.map(Duration::from_secs),
                test_button,
                interactive,
                quiet_live_stdout: interactive,
            };

            run_headless_session(xhome, run_cfg, cmd_rx).await
        }),
    }
}

async fn resolve_client_and_console(
    token_path: &std::path::Path,
    region: Option<&str>,
    res_profile: ResolutionProfile,
    console: Option<&str>,
    wake_ip: Option<Ipv4Addr>,
    auto_login_if_missing: bool,
) -> Result<(XHomeClient, RemoteConsole)> {
    let auth = AuthClient::new()?;
    if auto_login_if_missing && load_tokens(token_path)?.is_none() {
        println!("No cached login tokens found — starting one-time Microsoft Device Code sign-in...");
        let _ = auth.interactive_device_login(token_path).await?;
    }
    let creds = auth.ensure_xhome_credentials(token_path, region).await?;
    let xhome = XHomeClient::new(creds.base_uri, creds.gs_token, res_profile)?;

    let consoles = xhome.list_consoles().await?;
    let chosen = if let Some(query) = console {
        consoles
            .iter()
            .find(|c| {
                c.server_id.eq_ignore_ascii_case(query)
                    || c.device_name.eq_ignore_ascii_case(query)
            })
            .ok_or_else(|| {
                anyhow!(
                    "Console `{query}` not found. Run `xstream consoles` to list available consoles."
                )
            })?
            .clone()
    } else {
        consoles
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("No paired Xbox consoles found on your account."))?
    };

    if let Some(ip) = wake_ip {
        println!(
            "[WAKE] Sending Wake-on-Xbox packets to {ip} for {} ({})...",
            chosen.device_name, chosen.server_id
        );
        let awake = wake_console(ip, &chosen.server_id, 5, Duration::from_millis(400))
            .await
            .context("Wake-on-Xbox failed")?;
        println!(
            "[WAKE] Console wake probe: {}",
            if awake {
                "RESPONDED"
            } else {
                "no ping reply yet, proceeding..."
            }
        );
    } else if chosen.power_state.eq_ignore_ascii_case("Off") {
        bail!(
            "Console `{}` reports powerState=Off. Power it on or pass --wake-ip <XBOX_LAN_IP> (or save it via `xstream config --wake-ip <IP>`) if it is in Sleep mode.",
            chosen.device_name
        );
    }

    Ok((xhome, chosen))
}
