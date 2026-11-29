use std::fmt::Display;
use std::net::{IpAddr, SocketAddr};

use reqwest::Url;

/// Which destinations an outbound request may reach.
///
/// Every outbound HTTP client in the server is built from one of these
/// (`crate::reqwest::ClientBuilder::build_with_policies`, `crate::ureq::Agent::new`),
/// and the policy is checked on the resolved address of every connection and redirect.
#[derive(Debug, Clone)]
pub struct IpPolicy {
    mode: Mode,
    allow_list: Vec<cidr::IpCidr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Every address is reachable.
    AllowAll,
    /// Public addresses are reachable; local ones only when allow-listed (SSRF guard).
    DenyLocal,
    /// Public addresses are never reachable; local ones only when allow-listed (private mode).
    LocalOnly,
}

impl IpPolicy {
    pub fn deny_all_local_ips() -> Self {
        Self::deny_local_ips(Default::default())
    }

    /// Deny local IPs, **except IPs in the `exceptions` list**
    pub fn deny_local_ips(exceptions: Vec<cidr::IpCidr>) -> Self {
        Self { mode: Mode::DenyLocal, allow_list: exceptions }
    }

    /// Private mode: deny every public IP, and every local IP **except those in `allowed`**.
    ///
    /// No allow-list entry can open a public address: an entry that covers one is ignored
    /// for it. Clients built with this policy also ignore `HTTP_PROXY`/`HTTPS_PROXY`/
    /// `ALL_PROXY`, because through a proxy the policy would only see the proxy's address.
    pub fn local_only(allowed: Vec<cidr::IpCidr>) -> Self {
        Self { mode: Mode::LocalOnly, allow_list: allowed }
    }

    /// Allow all IPs
    pub fn danger_always_allow() -> Self {
        Self { mode: Mode::AllowAll, allow_list: Default::default() }
    }

    /// Whether this policy forbids every public destination.
    pub fn is_local_only(&self) -> bool {
        self.mode == Mode::LocalOnly
    }

    /// Checks if the hostname is a direct URL, and if so performs [`Self::check_ip`] on it.
    pub fn check_ip_in_hostname(&self, url: &Url) -> Result<(), Error> {
        let Some(host) = url.host() else { return Ok(()) };

        match host {
            url::Host::Domain(_) => Ok(()),
            url::Host::Ipv4(ipv4_addr) => self.check_ip(IpAddr::V4(ipv4_addr)),
            url::Host::Ipv6(ipv6_addr) => match ipv6_addr.to_ipv4_mapped() {
                Some(ipv4_addr) => self.check_ip(IpAddr::V4(ipv4_addr)),
                None => self.check_ip(IpAddr::V6(ipv6_addr)),
            },
        }
    }

    pub fn check_socket_addr(&self, addr: SocketAddr) -> Result<(), Error> {
        self.check_ip(addr.ip())
    }

    pub fn check_ip(&self, addr: IpAddr) -> Result<(), Error> {
        let is_global = match addr {
            IpAddr::V4(ipv4_addr) => is_global_4(ipv4_addr),
            IpAddr::V6(ipv6_addr) => match ipv6_addr.to_ipv4_mapped() {
                Some(ipv4_addr) => is_global_4(ipv4_addr),
                None => is_global_6(ipv6_addr),
            },
        };

        match self.mode {
            Mode::AllowAll => Ok(()),
            Mode::DenyLocal if is_global => Ok(()),
            Mode::LocalOnly if is_global => Err(Error::DeniedGlobalIp),
            Mode::DenyLocal | Mode::LocalOnly => {
                if self.allow_list.iter().any(|cidr| cidr.contains(&addr)) {
                    Ok(())
                } else {
                    Err(Error::DeniedLocalIp)
                }
            }
        }
    }
}

#[derive(Debug)]
pub enum Error {
    DeniedLocalIp,
    /// Private mode refused a public destination.
    DeniedGlobalIp,
}

impl Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::DeniedLocalIp => f.write_str("Rejected IP"),
            Error::DeniedGlobalIp => {
                f.write_str("Rejected IP: private mode forbids requests to public addresses")
            }
        }
    }
}

impl std::error::Error for Error {}

/// See <https://doc.rust-lang.org/src/core/net/ip_addr.rs.html#839>
fn is_global_4(ipv4_addr: std::net::Ipv4Addr) -> bool {
    !(ipv4_addr.octets()[0] == 0 // "This network"
            || ipv4_addr.is_private()
            || ipv4_addr.octets()[0] == 100 && (ipv4_addr.octets()[1] & 0b1100_0000 == 0b0100_0000) // is_shared
            || ipv4_addr.is_loopback()
            || ipv4_addr.is_link_local()
            // addresses reserved for future protocols (`192.0.0.0/24`)
            // .9 and .10 are documented as globally reachable so they're excluded
            || (
                ipv4_addr.octets()[0] == 192 && ipv4_addr.octets()[1] == 0 && ipv4_addr.octets()[2] == 0
                && ipv4_addr.octets()[3] != 9 && ipv4_addr.octets()[3] != 10
            )
            || ipv4_addr.is_documentation()
            || ipv4_addr.octets()[0] == 198 && (ipv4_addr.octets()[1] & 0xfe) == 18 // is_benchmarking
            || ipv4_addr.octets()[0] & 240 == 240 && !ipv4_addr.is_broadcast() // is_reserved
            || ipv4_addr.is_broadcast())
}

/// See <https://doc.rust-lang.org/src/core/net/ip_addr.rs.html#1604>
#[allow(clippy::manual_range_contains)] // we reuse std's implementation which has this particular lint ringing
fn is_global_6(ipv6_addr: std::net::Ipv6Addr) -> bool {
    !(ipv6_addr.is_unspecified()
            || ipv6_addr.is_loopback()
            // IPv4-mapped Address (`::ffff:0:0/96`)
            || matches!(ipv6_addr.segments(), [0, 0, 0, 0, 0, 0xffff, _, _])
            // IPv4-IPv6 Translat. (`64:ff9b:1::/48`)
            || matches!(ipv6_addr.segments(), [0x64, 0xff9b, 1, _, _, _, _, _])
            // Discard-Only Address Block (`100::/64`)
            || matches!(ipv6_addr.segments(), [0x100, 0, 0, 0, _, _, _, _])
            // IETF Protocol Assignments (`2001::/23`)
            || (matches!(ipv6_addr.segments(), [0x2001, b, _, _, _, _, _, _] if b < 0x200)
                && !(
                    // Port Control Protocol Anycast (`2001:1::1`)
                    u128::from_be_bytes(ipv6_addr.octets()) == 0x2001_0001_0000_0000_0000_0000_0000_0001
                    // Traversal Using Relays around NAT Anycast (`2001:1::2`)
                    || u128::from_be_bytes(ipv6_addr.octets()) == 0x2001_0001_0000_0000_0000_0000_0000_0002
                    // AMT (`2001:3::/32`)
                    || matches!(ipv6_addr.segments(), [0x2001, 3, _, _, _, _, _, _])
                    // AS112-v6 (`2001:4:112::/48`)
                    || matches!(ipv6_addr.segments(), [0x2001, 4, 0x112, _, _, _, _, _])
                    // ORCHIDv2 (`2001:20::/28`)
                    // Drone Remote ID Protocol Entity Tags (DETs) Prefix (`2001:30::/28`)`
                    || matches!(ipv6_addr.segments(), [0x2001, b, _, _, _, _, _, _] if b >= 0x20 && b <= 0x3F)
                ))
            // 6to4 (`2002::/16`) – it's not explicitly documented as globally reachable,
            // IANA says N/A.
            || matches!(ipv6_addr.segments(), [0x2002, _, _, _, _, _, _, _])
            || matches!(ipv6_addr.segments(), [0x2001, 0xdb8, ..] | [0x3fff, 0..=0x0fff, ..]) // is_documentation
            // Segment Routing (SRv6) SIDs (`5f00::/16`)
            || matches!(ipv6_addr.segments(), [0x5f00, ..])
            || ipv6_addr.is_unique_local()
            || ipv6_addr.is_unicast_link_local())
}
