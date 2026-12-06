"""Self-signed HTTPS certificate for `python run_arena.py --https` (uses the cryptography package).

Browsers only allow the camera on localhost or HTTPS. With this certificate phones on the same
network can open https://<LAN-IP>:8000 after accepting a "not secure / not private" warning once.
Files go to arena/certs/ (git-ignored). A certificate is reused while it still covers every
requested host and is not about to expire.
"""
import datetime
import ipaddress
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

CERT_DIR = Path(__file__).resolve().parent / 'certs'


def _san(hosts):
    names = []
    for h in hosts:
        try:
            names.append(x509.IPAddress(ipaddress.ip_address(h)))
        except ValueError:
            names.append(x509.DNSName(h))
    return names


def covered_hosts(cert):
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return set()
    return {str(v) for v in san.get_values_for_type(x509.IPAddress)} | set(san.get_values_for_type(x509.DNSName))


def ensure_certificate(hosts, directory=CERT_DIR, days=365):
    """Return (cert_path, key_path), creating a new self-signed certificate when needed."""
    hosts = list(dict.fromkeys(['localhost', '127.0.0.1', *[h for h in hosts if h]]))
    directory = Path(directory)
    cert_path, key_path = directory / 'cert.pem', directory / 'key.pem'
    now = datetime.datetime.now(datetime.timezone.utc)
    if cert_path.exists() and key_path.exists():
        try:
            cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
            if set(hosts) <= covered_hosts(cert) and cert.not_valid_after_utc - now > datetime.timedelta(days=7):
                return cert_path, key_path
        except ValueError:
            pass
    directory.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'Sign Arena (self-signed)')])
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=days))
            .add_extension(x509.SubjectAlternativeName(_san(hosts)), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                           serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path
