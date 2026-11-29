//! Authenticated, bounded QUIC transport for native activation frames.
//!
//! The caller owns endpoint lifecycle and peer admission. A receiver must supply
//! the expected iroh endpoint identity; a successfully encrypted connection to
//! an arbitrary peer is not sufficient authorization.

use anyhow::{Context, Result, bail};
use iroh::{EndpointId, endpoint::Connection};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::types::{ActivationDesc, ActivationFrame};

/// Dedicated ALPN; activation bytes are never multiplexed with HTTP/control traffic.
pub const ACTIVATION_ALPN: &[u8] = b"ossin/activation-frame/1";
const WIRE_MAGIC: &[u8; 4] = b"OSAF";
const HEADER_BYTES: usize = 48;
const MAX_DESCRIPTOR_BYTES: usize = 64 * 1024;
/// Hard upper bound even if a caller accidentally configures a larger limit.
pub const MAX_ACTIVATION_PAYLOAD_BYTES: u64 = 256 * 1024 * 1024;

/// Send one descriptor-plus-payload activation frame on a fresh QUIC bi-stream.
pub async fn send_activation_frame(
    connection: &Connection,
    frame: &ActivationFrame,
) -> Result<()> {
    frame.validate_payload_len()?;
    let payload_len = u64::try_from(frame.payload.len())
        .context("activation payload length exceeds u64")?;
    if payload_len > MAX_ACTIVATION_PAYLOAD_BYTES {
        bail!("activation payload exceeds transport maximum");
    }

    let descriptor = serde_json::to_vec(&frame.desc)
        .context("serialize activation descriptor")?;
    if descriptor.is_empty() || descriptor.len() > MAX_DESCRIPTOR_BYTES {
        bail!("activation descriptor exceeds transport maximum");
    }

    let digest = Sha256::digest(&frame.payload);
    let mut header = [0_u8; HEADER_BYTES];
    header[..4].copy_from_slice(WIRE_MAGIC);
    header[4..8].copy_from_slice(
        &u32::try_from(descriptor.len())
            .context("activation descriptor length exceeds u32")?
            .to_be_bytes(),
    );
    header[8..16].copy_from_slice(&payload_len.to_be_bytes());
    header[16..48].copy_from_slice(&digest);

    let (mut send, _recv) = connection
        .open_bi()
        .await
        .context("open activation QUIC stream")?;
    send.write_all(&header).await.context("write activation header")?;
    send.write_all(&descriptor)
        .await
        .context("write activation descriptor")?;
    send.write_all(&frame.payload)
        .await
        .context("write activation payload")?;
    send.finish().context("finish activation stream")?;
    Ok(())
}

/// Receive one activation frame, rejecting unauthorized peers and oversized or
/// malformed wire data before allocating the payload buffer.
pub async fn receive_activation_frame(
    connection: &Connection,
    expected_peer: EndpointId,
    max_payload_bytes: u64,
) -> Result<ActivationFrame> {
    if connection.remote_id() != expected_peer {
        bail!("activation peer identity does not match the admitted endpoint");
    }
    let effective_limit = max_payload_bytes.min(MAX_ACTIVATION_PAYLOAD_BYTES);
    let (_send, mut recv) = connection
        .accept_bi()
        .await
        .context("accept activation QUIC stream")?;

    let mut header = [0_u8; HEADER_BYTES];
    recv.read_exact(&mut header)
        .await
        .context("read activation header")?;
    if &header[..4] != WIRE_MAGIC {
        bail!("activation wire magic mismatch");
    }

    let descriptor_len = u32::from_be_bytes(header[4..8].try_into()?) as usize;
    let payload_len = u64::from_be_bytes(header[8..16].try_into()?);
    if descriptor_len == 0 || descriptor_len > MAX_DESCRIPTOR_BYTES {
        bail!("activation descriptor length is outside the permitted range");
    }
    if payload_len > effective_limit {
        bail!("activation payload exceeds receiver limit");
    }

    let mut descriptor_bytes = vec![0_u8; descriptor_len];
    recv.read_exact(&mut descriptor_bytes)
        .await
        .context("read activation descriptor")?;
    let desc: ActivationDesc = serde_json::from_slice(&descriptor_bytes)
        .context("decode activation descriptor")?;
    if desc.payload_bytes != payload_len {
        bail!("activation descriptor payload length does not match wire header");
    }

    let payload_len_usize =
        usize::try_from(payload_len).context("activation payload does not fit address space")?;
    let mut payload = vec![0_u8; payload_len_usize];
    recv.read_exact(&mut payload)
        .await
        .context("read activation payload")?;
    let digest = Sha256::digest(&payload);
    if digest.as_slice() != &header[16..48] {
        bail!("activation payload digest mismatch");
    }

    let part_count = usize::try_from(desc.part_count)
        .context("activation part count does not fit address space")?;
    if part_count > desc.parts.len() {
        bail!("activation part count exceeds descriptor capacity");
    }
    for part in desc.parts.iter().take(part_count) {
        let end = part
            .payload_offset
            .checked_add(part.payload_bytes)
            .context("activation part range overflow")?;
        if end > payload_len {
            bail!("activation part range exceeds payload");
        }
    }

    Ok(ActivationFrame { desc, payload })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ActivationPartDesc;
    use iroh::{Endpoint, EndpointAddr, RelayMode, SecretKey, endpoint::presets};
    use std::net::{Ipv4Addr, SocketAddr};

    async fn local_endpoint() -> Endpoint {
        Endpoint::builder(presets::Minimal)
            .secret_key(SecretKey::generate())
            .alpns(vec![ACTIVATION_ALPN.to_vec()])
            .relay_mode(RelayMode::Disabled)
            .bind_addr(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("configure loopback bind")
            .bind()
            .await
            .expect("bind loopback endpoint")
    }

    #[tokio::test]
    async fn transfers_activation_frame_over_authenticated_quic_stream() {
        let server = local_endpoint().await;
        let client = local_endpoint().await;
        let server_addr = EndpointAddr::new(server.id())
            .with_ip_addr(server.bound_sockets()[0]);
        let accept_task = tokio::spawn(async move {
            let incoming = server.accept().await.expect("incoming connection");
            let accepting = incoming.accept().expect("accept incoming connection");
            let connection = accepting.await.expect("complete server handshake");
            (server, connection)
        });

        let client_connection = client
            .connect(server_addr, ACTIVATION_ALPN)
            .await
            .expect("connect to loopback server");
        let (_server_endpoint, server_connection) =
            accept_task.await.expect("server task");

        let payload = vec![0x5a; 4096];
        let frame = ActivationFrame {
            desc: ActivationDesc {
                version: 1,
                producer_stage_index: 0,
                layer_start: 0,
                layer_end: 1,
                token_count: 2,
                sequence_count: 1,
                part_count: 1,
                payload_bytes: payload.len() as u64,
                frontier_identity: [0x2a; 32],
                parts: {
                    let mut parts = [ActivationPartDesc::default(); 8];
                    parts[0].payload_offset = 0;
                    parts[0].payload_bytes = payload.len() as u64;
                    parts
                },
            },
            payload,
        };

        let (sent, received) = tokio::join!(
            send_activation_frame(&client_connection, &frame),
            receive_activation_frame(&server_connection, client.id(), MAX_ACTIVATION_PAYLOAD_BYTES)
        );
        sent.expect("send activation frame");
        let received = received.expect("receive activation frame");
        assert_eq!(received, frame);

        client.close().await;
        _server_endpoint.close().await;
    }

    #[tokio::test]
    async fn rejects_activation_from_an_unadmitted_peer() {
        let server = local_endpoint().await;
        let client = local_endpoint().await;
        let server_addr = EndpointAddr::new(server.id())
            .with_ip_addr(server.bound_sockets()[0]);
        let accept_task = tokio::spawn(async move {
            let incoming = server.accept().await.expect("incoming connection");
            let accepting = incoming.accept().expect("accept incoming connection");
            let connection = accepting.await.expect("complete server handshake");
            (server, connection)
        });
        let client_connection = client
            .connect(server_addr, ACTIVATION_ALPN)
            .await
            .expect("connect to loopback server");
        let (_server_endpoint, server_connection) =
            accept_task.await.expect("server task");

        let wrong_peer = Endpoint::builder(presets::Minimal)
            .secret_key(SecretKey::generate())
            .bind()
            .await
            .expect("bind unrelated endpoint")
            .id();
        let result = receive_activation_frame(
            &server_connection,
            wrong_peer,
            MAX_ACTIVATION_PAYLOAD_BYTES,
        )
        .await;
        assert!(result.is_err());

        client.close().await;
        _server_endpoint.close().await;
    }
}
