//! Cross-process integration test for the activation-frame QUIC transport.
//!
//! The parent test process launches two independent copies of this test binary:
//! one owns the receiver endpoint and the other owns the sender endpoint. This
//! catches accidental reliance on shared in-process state in the transport.
use anyhow::{Context, Result, ensure};
use iroh::{Endpoint, EndpointAddr, RelayMode, SecretKey, endpoint::presets};
use skippy_runtime::{
    ActivationDesc, ActivationFrame,
    activation_transport::{
        ACTIVATION_ALPN, MAX_ACTIVATION_PAYLOAD_BYTES, receive_activation_frame,
        send_activation_frame,
    },
};
use std::{
    io::{BufRead, BufReader, Write},
    net::{Ipv4Addr, SocketAddr},
    process::{Command, Stdio},
};

async fn endpoint(secret_key: SecretKey) -> Result<Endpoint> {
    Ok(Endpoint::builder(presets::Minimal)
        .secret_key(secret_key)
        .alpns(vec![ACTIVATION_ALPN.to_vec()])
        .relay_mode(RelayMode::Disabled)
        .bind_addr(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))?
        .bind()
        .await?)
}

#[tokio::test]
async fn quic_activation_handoff_between_separate_processes() -> Result<()> {
    match std::env::var("OSSIN_QUIC_PROCESS_ROLE").as_deref() {
        Ok("server") => {
            let server = endpoint(SecretKey::generate()).await?;
            let address = server.bound_sockets()[0];
            writeln!(
                std::io::stdout(),
                "OSSIN_QUIC_READY {} {}",
                server.id(),
                address
            )?;
            std::io::stdout().flush()?;
            eprintln!("OSSIN_QUIC_SERVER: ready; waiting for incoming connection");
            let incoming =
                tokio::time::timeout(std::time::Duration::from_secs(30), server.accept())
                    .await
                    .context("timed out waiting for client")?
                    .context("server endpoint closed before client arrived")?;
            eprintln!("OSSIN_QUIC_SERVER: incoming connection received");
            let accepting = incoming
                .accept()
                .context("failed to accept incoming connection")?;
            let connection = tokio::time::timeout(std::time::Duration::from_secs(30), accepting)
                .await
                .context("timed out during server handshake")??;
            eprintln!("OSSIN_QUIC_SERVER: handshake complete; accepting activation frame");
            let frame = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                receive_activation_frame(
                    &connection,
                    SecretKey::from_bytes(&[0x55; 32]).public(),
                    MAX_ACTIVATION_PAYLOAD_BYTES,
                ),
            )
            .await
            .context("timed out receiving activation frame")??;
            eprintln!("OSSIN_QUIC_SERVER: activation frame received");
            ensure!(frame.payload == vec![0x6d; 32 * 1024], "payload mismatch");
            ensure!(frame.desc.producer_stage_index == 3, "descriptor mismatch");
            let (mut ack_send, mut ack_recv) =
                tokio::time::timeout(std::time::Duration::from_secs(10), connection.open_bi())
                    .await
                    .context("server timed out opening acknowledgement stream")??;
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                tokio::io::AsyncWriteExt::write_all(&mut ack_send, b"OK"),
            )
            .await
            .context("server timed out writing acknowledgement")??;
            eprintln!("OSSIN_QUIC_SERVER: acknowledgement sent");
            let mut confirmation = [0_u8; 2];
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                tokio::io::AsyncReadExt::read_exact(&mut ack_recv, &mut confirmation),
            )
            .await
            .context("server timed out reading client acknowledgement confirmation")??;
            ensure!(
                &confirmation == b"OK",
                "client acknowledgement confirmation mismatch"
            );
            eprintln!("OSSIN_QUIC_SERVER: client confirmed acknowledgement");
            tokio::io::AsyncWriteExt::write_all(&mut ack_send, b"DONE")
                .await
                .context("server failed sending final acknowledgement")?;
            eprintln!("OSSIN_QUIC_SERVER: final acknowledgement sent");
            let mut final_confirmation = [0_u8; 4];
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                tokio::io::AsyncReadExt::read_exact(&mut ack_recv, &mut final_confirmation),
            )
            .await
            .context("server timed out waiting for final acknowledgement confirmation")??;
            ensure!(
                &final_confirmation == b"GOT!",
                "client final acknowledgement confirmation mismatch"
            );
            ack_send.finish()?;
            eprintln!("OSSIN_QUIC_SERVER: client confirmed final acknowledgement");
            Ok(())
        }
        Ok("client") => {
            let id: iroh::EndpointId = std::env::var("OSSIN_QUIC_SERVER_ID")?.parse()?;
            let address: SocketAddr = std::env::var("OSSIN_QUIC_SERVER_ADDR")?.parse()?;
            let client = endpoint(SecretKey::from_bytes(&[0x55; 32])).await?;
            let connection = client
                .connect(EndpointAddr::new(id).with_ip_addr(address), ACTIVATION_ALPN)
                .await
                .context("client QUIC connect/handshake failed")?;
            let frame = ActivationFrame {
                desc: ActivationDesc {
                    version: 1,
                    producer_stage_index: 3,
                    layer_start: 3,
                    layer_end: 6,
                    token_count: 7,
                    sequence_count: 1,
                    part_count: 0,
                    payload_bytes: 32 * 1024,
                    frontier_identity: [0x31; 32],
                    parts: Default::default(),
                },
                payload: vec![0x6d; 32 * 1024],
            };
            send_activation_frame(&connection, &frame)
                .await
                .context("client failed to send activation frame")?;
            let (mut ack_send, mut ack_recv) =
                tokio::time::timeout(std::time::Duration::from_secs(10), connection.accept_bi())
                    .await
                    .context("client timed out waiting for receiver acknowledgement stream")??;
            let mut ack = [0_u8; 2];
            tokio::io::AsyncReadExt::read_exact(&mut ack_recv, &mut ack)
                .await
                .context("client failed reading receiver acknowledgement")?;
            ensure!(&ack == b"OK", "server acknowledgement mismatch");
            tokio::io::AsyncWriteExt::write_all(&mut ack_send, b"OK")
                .await
                .context("client failed to confirm receiver acknowledgement")?;
            let mut final_ack = [0_u8; 4];
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                tokio::io::AsyncReadExt::read_exact(&mut ack_recv, &mut final_ack),
            )
            .await
            .context("client timed out waiting for final server acknowledgement")??;
            ensure!(
                &final_ack == b"DONE",
                "final server acknowledgement mismatch"
            );
            tokio::io::AsyncWriteExt::write_all(&mut ack_send, b"GOT!")
                .await
                .context("client failed confirming final server acknowledgement")?;
            ack_send.finish()?;
            // Let the receiver consume the final confirmation and finish its stream before shutdown.
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            client.close().await;
            Ok(())
        }
        _ => {
            let executable = std::env::current_exe()?;
            let mut server = Command::new(&executable)
                .args([
                    "--exact",
                    "quic_activation_handoff_between_separate_processes",
                    "--nocapture",
                ])
                .env("OSSIN_QUIC_PROCESS_ROLE", "server")
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;
            let stdout = server.stdout.take().context("server stdout unavailable")?;
            let mut reader = BufReader::new(stdout);
            let mut ready = String::new();
            loop {
                ready.clear();
                let count = reader.read_line(&mut ready)?;
                if count == 0 {
                    let status = server.wait()?;
                    anyhow::bail!("server exited before ready signal: {status}");
                }
                if ready.starts_with("OSSIN_QUIC_READY ") {
                    break;
                }
            }
            let fields: Vec<_> = ready.split_whitespace().collect();
            ensure!(fields.len() == 3, "malformed server ready line: {ready}");
            let client_status = Command::new(&executable)
                .args([
                    "--exact",
                    "quic_activation_handoff_between_separate_processes",
                    "--nocapture",
                ])
                .env("OSSIN_QUIC_PROCESS_ROLE", "client")
                .env("OSSIN_QUIC_SERVER_ID", fields[1])
                .env("OSSIN_QUIC_SERVER_ADDR", fields[2])
                .status()?;
            ensure!(
                client_status.success(),
                "client process failed: {client_status}"
            );
            drop(reader);
            let server_status = server.wait()?;
            ensure!(
                server_status.success(),
                "server process failed: {server_status}"
            );
            Ok(())
        }
    }
}
