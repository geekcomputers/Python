"""Run a basic health check on a remote server.

- DNS lookup
- Ping, to see if the host is up
- HTTP status code
- SSL/TLS certificate details
"""

import hashlib
import platform
import socket
import ssl
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

TIMEOUT = 10  # seconds


def lookup(host: str) -> list[str]:
    """Return the distinct IP addresses of the host.

    >>> lookup("127.0.0.1")
    ['127.0.0.1']
    """
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def ping(host: str) -> bool:
    """Return True if the host answers a single ping."""
    count_flag = "-n" if platform.system() == "Windows" else "-c"
    try:
        result = subprocess.run(
            ["ping", count_flag, "1", host],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def http_status(host: str, port: int) -> int:
    """Return the HTTP status code of the home page."""
    try:
        with urlopen(f"https://{host}:{port}", timeout=TIMEOUT) as response:
            return response.status
    except HTTPError as error:  # the server answered with an error code
        return error.code


def certificate_info(host: str, port: int) -> dict[str, str]:
    """Return the details of the server's SSL/TLS certificate."""
    context = ssl.create_default_context()
    with (
        socket.create_connection((host, port), timeout=TIMEOUT) as connection,
        context.wrap_socket(connection, server_hostname=host) as server,
    ):
        cert = server.getpeercert()
        subject = dict(item[0] for item in cert["subject"])
        issuer = dict(item[0] for item in cert["issuer"])
        return {
            "issued to": subject.get("commonName", "unknown"),
            "issued by": issuer.get("commonName", "unknown"),
            "valid from": cert["notBefore"],
            "valid to": cert["notAfter"],
            "serial number": cert["serialNumber"],
            "SHA256": hashlib.sha256(server.getpeercert(True)).hexdigest(),
            "TLS version": server.version(),
        }


def main() -> None:
    host = input("Host name (example github.com): ").strip()
    port = int(input("Port (default 443): ").strip() or 443)

    try:
        print("IP addresses:", ", ".join(lookup(host)))
    except socket.gaierror as error:
        print(f"DNS lookup failed: {error}")
        return

    # Some servers block ping, so no reply does not always mean it is down
    print("Ping:", "OK" if ping(host) else "no reply")

    try:
        print("HTTP status:", http_status(host, port))
    except (URLError, OSError) as error:
        print(f"HTTP request failed: {error}")

    try:
        for name, value in certificate_info(host, port).items():
            print(f"{name}: {value}")
    except OSError as error:  # ssl.SSLError is an OSError as well
        print(f"Certificate check failed: {error}")


if __name__ == "__main__":
    main()
