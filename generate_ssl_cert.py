from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parent
cert = base / "ssl_cert.pem"
key = base / "ssl_key.pem"

# Generate using Python's ssl/cryptography is non-trivial without deps.
# Prefer openssl if available; otherwise we create a minimal self-signed via OpenSSL CLI.
# If openssl isn't available, we abort with a clear message.

def which(cmd: str) -> bool:
    import shutil
    return shutil.which(cmd) is not None

if cert.exists() and key.exists():
    print("ssl_cert.pem and ssl_key.pem already exist")
    sys.exit(0)

if not which("openssl"):
    raise SystemExit(
        "OpenSSL CLI not found. Install OpenSSL or generate ssl_cert.pem/ssl_key.pem manually in the project folder."
    )

# 1) Create a self-signed certificate valid for 365 days
subprocess.check_call([
    "openssl",
    "req",
    "-x509",
    "-newkey",
    "rsa:2048",
    "-nodes",
    "-keyout",
    str(key),
    "-out",
    str(cert),
    "-days",
    "365",
    "-subj",
    "/C=US/ST=Local/L=Local/O=SentinelAI/OU=Dev/CN=localhost",
])

print("Generated:", cert)
print("Generated:", key)

