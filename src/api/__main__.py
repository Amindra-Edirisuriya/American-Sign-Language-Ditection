"""Start the UnMuted web app.

    python -m src.api                 # http://localhost:8000 (camera works on localhost)
    python -m src.api --https         # https://<LAN-IP>:8000 with a self-signed certificate
    python -m src.api --port 8080 --model logistic_regression

Browsers allow the camera only on localhost or HTTPS. For other devices use --https (phones show
a certificate warning once) or a free HTTPS tunnel:  cloudflared tunnel --url http://localhost:8000
Defaults can also come from environment variables (see .env.example): UNMUTED_HOST,
UNMUTED_PORT, UNMUTED_MODEL. Command-line options win over them.
See README, section "UnMuted".
"""
import argparse
import os
import socket
import sys

from src.common import MODEL_NAMES


def lan_ip():
    """Best-guess LAN address. Connecting a UDP socket sends no packets."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
        return None if ip.startswith('127.') else ip
    except OSError:
        return None
    finally:
        s.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', default=os.environ.get('UNMUTED_HOST', '0.0.0.0'))
    p.add_argument('--port', type=int, default=int(os.environ.get('UNMUTED_PORT', '8000')))
    p.add_argument('--model', choices=list(MODEL_NAMES), default=os.environ.get('UNMUTED_MODEL') or None, help='default: reports/results/selection.json')
    p.add_argument('--https', action='store_true', help='serve HTTPS with a self-signed certificate (src/api/certs/)')
    a = p.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)      # show the URLs at once, even when logged

    import uvicorn
    from src.api.model import ModelService
    from src.api.server import create_app

    service = ModelService(a.model)
    app = create_app(service)
    ip = lan_ip()
    ssl = {}
    scheme = 'http'
    if a.https:
        from src.api.tls import ensure_certificate
        cert, key = ensure_certificate([ip] if ip else [])
        ssl = {'ssl_certfile': str(cert), 'ssl_keyfile': str(key)}
        scheme = 'https'
    print(f'\nUnMuted  |  model: {service.name}')
    print(f'  This computer : {scheme}://localhost:{a.port}')
    if ip:
        print(f'  Same network  : {scheme}://{ip}:{a.port}')
        if a.https:
            print('                  (self-signed: accept the browser warning once on each device)')
        else:
            print('                  (other devices need HTTPS for the camera: use --https or cloudflared)')
    print(f'  Projector     : {scheme}://localhost:{a.port}/board.html')
    print('  If other devices cannot connect, allow Python through Windows Firewall (private networks).')
    print('  Keep this window open while you play. Press Ctrl+C to stop.\n')
    try:
        # log_level info: uvicorn reports "running on ..." and any reason for stopping;
        # access_log off: no line per page request.
        uvicorn.run(app, host=a.host, port=a.port, log_level='info', access_log=False, ws_max_size=65536, **ssl)
    except KeyboardInterrupt:
        pass
    finally:
        print('\nUnMuted stopped. If you did not press Ctrl+C, the reason is in the lines above.')
        print(f'Port {a.port} busy? Try:  python -m src.api --port 8080')


if __name__ == '__main__':
    main()
