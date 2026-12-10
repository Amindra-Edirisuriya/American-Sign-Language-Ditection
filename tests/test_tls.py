from cryptography import x509

from src.api.tls import ensure_certificate, covered_hosts


def test_self_signed_certificate_covers_hosts_and_is_reused(tmp_path):
    cert_path, key_path = ensure_certificate(['192.168.1.20'], directory=tmp_path)
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    assert {'localhost', '127.0.0.1', '192.168.1.20'} <= covered_hosts(cert)
    assert b'PRIVATE KEY' in key_path.read_bytes()
    stamp = cert_path.read_bytes()
    ensure_certificate(['192.168.1.20'], directory=tmp_path)
    assert cert_path.read_bytes() == stamp                     # still valid -> reused
    ensure_certificate(['10.0.0.5'], directory=tmp_path)        # new LAN IP -> regenerated
    assert '10.0.0.5' in covered_hosts(x509.load_pem_x509_certificate(cert_path.read_bytes()))
