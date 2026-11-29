use std::ops::Deref;

pub use ureq::{
    AsSendBody, Body, BodyBuilder, BodyWithConfig, Error, Proxy, ProxyBuilder, ProxyProtocol,
    RequestBuilder, RequestExt, ResponseExt, SendBody, Timeout, http, middleware, tls, typestate,
    unversioned,
};

use crate::policy::IpPolicy;

pub mod config;
mod resolver;

#[derive(Debug, Clone)]
pub struct Agent {
    inner: ::ureq::Agent,
}

impl Agent {
    /// Builds an agent whose every connection is checked against `ip_policy`.
    ///
    /// Takes the builder rather than a built config so that a local-only policy can drop the
    /// proxy ureq reads from `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`: through a proxy the
    /// resolver only sees the proxy's address and never the destination's.
    pub fn new(config: config::ConfigBuilder, ip_policy: IpPolicy) -> Self {
        let config = if ip_policy.is_local_only() { config.without_proxy() } else { config };
        Self {
            inner: ::ureq::Agent::with_parts(
                config.build().0,
                unversioned::transport::DefaultConnector::default(),
                resolver::ExternalRequestResolver::new(ip_policy),
            ),
        }
    }
}

/// Whether retrying `error` can never succeed: the URI is malformed, or the IP policy refused
/// its destination. Retrying either only delays the failure.
pub fn is_permanent(error: &Error) -> bool {
    matches!(error, Error::BadUri(_))
}

impl Deref for Agent {
    type Target = ::ureq::Agent;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
