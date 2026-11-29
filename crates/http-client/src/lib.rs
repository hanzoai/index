pub mod reqwest;
pub mod ureq;

pub mod policy;

#[cfg(test)]
mod tests {
    use crate::policy::IpPolicy;

    #[test]
    fn ureq_direct_ip() {
        let config = crate::ureq::config::Config::builder()
            .prepare(|builder| builder.timeout_global(Some(std::time::Duration::from_millis(100))));
        let agent = crate::ureq::Agent::new(config, IpPolicy::deny_all_local_ips());
        assert!(matches!(
            agent.post("http://10.0.0.2:7700").send("HELO"),
            Err(::ureq::Error::BadUri(_))
        ));
    }

    #[test]
    fn ureq_redirect() {}

    #[test]
    fn ureq_hostname() {
        let config = crate::ureq::config::Config::builder()
            .prepare(|builder| builder.timeout_global(Some(std::time::Duration::from_millis(100))));
        let agent = crate::ureq::Agent::new(config, IpPolicy::deny_all_local_ips());
        assert!(matches!(agent.get("https://localhost").call(), Err(::ureq::Error::BadUri(_))));
    }

    #[test]
    fn reqwest_direct_ip() {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let client = crate::reqwest::ClientBuilder::new()
                .prepare(|builder| builder.timeout(std::time::Duration::from_millis(100)))
                .build_with_policies(IpPolicy::deny_all_local_ips(), Default::default())
                .unwrap();
            let err = client.get("http://10.0.0.1:7700").send().await.unwrap_err();
            let mut origin: &dyn std::error::Error = &err;
            while let Some(source) = origin.source() {
                origin = source;
            }

            assert_eq!(format!("{origin:?}"), "Policy(DeniedLocalIp)");
        })
    }

    #[test]
    fn reqwest_redirect() {}

    #[test]
    fn reqwest_hostname() {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let client = crate::reqwest::ClientBuilder::new()
                .build_with_policies(IpPolicy::deny_all_local_ips(), Default::default())
                .unwrap();
            let err = client.get("http://localhost:7700").send().await.unwrap_err();
            let crate::reqwest::Error::Reqwest(err) = err else {
                panic!("Errors during DNS resolution are reqwest errors")
            };
            let mut origin: &dyn std::error::Error = &err;
            while let Some(source) = origin.source() {
                origin = source;
            }

            assert_eq!(format!("{origin:?}"), "DeniedLocalIp");
        })
    }

    #[tokio::test]
    async fn reqwest_mapped_ipv4() {
        let client = crate::reqwest::ClientBuilder::new()
            .prepare(|builder| builder.timeout(std::time::Duration::from_millis(100)))
            .build_with_policies(IpPolicy::deny_all_local_ips(), Default::default())
            .unwrap();
        let err = client.get("http://[::ffff:172.17.0.1]:9999").send().await.unwrap_err();
        let mut origin: &dyn std::error::Error = &err;
        while let Some(source) = origin.source() {
            origin = source;
        }

        assert_eq!(format!("{origin:?}"), "Policy(DeniedLocalIp)");
    }

    /// A TCP server on loopback that answers every connection with `200 ok` and counts them.
    /// It stands in for every destination an egress test must prove unreached: an embedder,
    /// a webhook receiver, a forwarding proxy.
    fn counting_server() -> (std::net::SocketAddr, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = hits.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                );
            }
        });
        (addr, hits)
    }

    fn root_cause(err: &dyn std::error::Error) -> String {
        let mut origin = err;
        while let Some(source) = origin.source() {
            origin = source;
        }
        format!("{origin:?}")
    }

    fn loopback() -> Vec<cidr::IpCidr> {
        vec!["127.0.0.1/32".parse().unwrap()]
    }

    #[test]
    fn local_only_denies_public_ip_even_when_allow_listed() {
        let policy =
            IpPolicy::local_only(vec!["0.0.0.0/0".parse().unwrap(), "::/0".parse().unwrap()]);
        assert!(matches!(
            policy.check_ip("93.184.216.34".parse().unwrap()),
            Err(crate::policy::Error::DeniedGlobalIp)
        ));
        assert!(matches!(
            policy.check_ip("2606:4700:4700::1111".parse().unwrap()),
            Err(crate::policy::Error::DeniedGlobalIp)
        ));
        // an IPv4-mapped IPv6 address is judged as the IPv4 address it carries
        assert!(matches!(
            policy.check_ip("::ffff:93.184.216.34".parse().unwrap()),
            Err(crate::policy::Error::DeniedGlobalIp)
        ));
        assert!(policy.check_ip("10.1.2.3".parse().unwrap()).is_ok());
    }

    #[test]
    fn local_only_denies_local_ip_that_is_not_allow_listed() {
        let policy = IpPolicy::local_only(loopback());
        assert!(policy.check_ip("127.0.0.1".parse().unwrap()).is_ok());
        assert!(matches!(
            policy.check_ip("192.168.1.10".parse().unwrap()),
            Err(crate::policy::Error::DeniedLocalIp)
        ));
    }

    #[tokio::test]
    async fn reqwest_local_only_reaches_allow_listed_loopback() {
        let (addr, hits) = counting_server();
        let client = crate::reqwest::ClientBuilder::new()
            .build_with_policies(IpPolicy::local_only(loopback()), Default::default())
            .unwrap();
        let response = client.get(format!("http://{addr}/")).send().await.unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reqwest_local_only_refuses_unlisted_loopback_without_connecting() {
        let (addr, hits) = counting_server();
        let client = crate::reqwest::ClientBuilder::new()
            .build_with_policies(IpPolicy::local_only(vec![]), Default::default())
            .unwrap();
        let err = client.get(format!("http://{addr}/")).send().await.unwrap_err();
        assert_eq!(root_cause(&err), "Policy(DeniedLocalIp)");
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// Through a proxy the resolver only sees the proxy's address. Before private mode existed,
    /// an allow-listed proxy therefore carried any destination out — this is the deny-local
    /// half, kept as a witness that the bypass is real.
    #[tokio::test]
    async fn reqwest_deny_local_sends_public_destination_through_allow_listed_proxy() {
        let (proxy, hits) = counting_server();
        let client = crate::reqwest::ClientBuilder::new()
            .prepare(|b| b.proxy(::reqwest::Proxy::all(format!("http://{proxy}")).unwrap()))
            .build_with_policies(IpPolicy::deny_local_ips(loopback()), Default::default())
            .unwrap();
        let _ = client.get("http://example.com/").send().await;
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reqwest_local_only_ignores_proxy_and_refuses_public_destination() {
        let (proxy, hits) = counting_server();
        let client = crate::reqwest::ClientBuilder::new()
            .prepare(|b| b.proxy(::reqwest::Proxy::all(format!("http://{proxy}")).unwrap()))
            .build_with_policies(IpPolicy::local_only(loopback()), Default::default())
            .unwrap();
        // A hostname, not an IP literal: literals are refused before any connection, so only a
        // name exercises the proxy path, where the proxy and not the resolver would resolve it.
        // Without a proxy the name is resolved here and refused (or fails to resolve offline).
        assert!(client.get("http://example.com/").send().await.is_err());
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0, "the proxy was reached");
    }

    #[test]
    fn ureq_local_only_reaches_allow_listed_loopback() {
        let (addr, hits) = counting_server();
        let agent = crate::ureq::Agent::new(
            crate::ureq::config::Config::builder(),
            IpPolicy::local_only(loopback()),
        );
        let response = agent.get(format!("http://{addr}/")).call().unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn ureq_local_only_refuses_public_ip() {
        let agent = crate::ureq::Agent::new(
            crate::ureq::config::Config::builder(),
            IpPolicy::local_only(loopback()),
        );
        assert!(matches!(agent.get("http://93.184.216.34/").call(), Err(::ureq::Error::BadUri(_))));
    }

    #[test]
    fn ureq_deny_local_sends_public_destination_through_allow_listed_proxy() {
        let (proxy, hits) = counting_server();
        let config = crate::ureq::config::Config::builder()
            .prepare(|b| b.proxy(Some(::ureq::Proxy::new(&format!("http://{proxy}")).unwrap())));
        let agent = crate::ureq::Agent::new(config, IpPolicy::deny_local_ips(loopback()));
        let _ = agent.get("http://93.184.216.34/").call();
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn ureq_local_only_ignores_proxy_and_refuses_public_destination() {
        let (proxy, hits) = counting_server();
        let config = crate::ureq::config::Config::builder()
            .prepare(|b| b.proxy(Some(::ureq::Proxy::new(&format!("http://{proxy}")).unwrap())));
        let agent = crate::ureq::Agent::new(config, IpPolicy::local_only(loopback()));
        assert!(matches!(agent.get("http://93.184.216.34/").call(), Err(::ureq::Error::BadUri(_))));
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0, "the proxy was reached");
    }
}
