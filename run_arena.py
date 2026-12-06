"""Start the Sign Arena web app.

    python run_arena.py                 # http://localhost:8000 (camera works on localhost)
    python run_arena.py --port 8080 --model logistic_regression

Other devices on the network need HTTPS for the camera: see README, section "Sign Arena".
"""
import argparse
import socket

from common import MODEL_NAMES


def lan_ip():
    """Best-guess LAN address. Connecting a UDP socket sends no packets."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--model', choices=list(MODEL_NAMES), help='default: results/selection.json')
    a = p.parse_args()

    import uvicorn
    from arena.model import ModelService
    from arena.server import create_app

    service = ModelService(a.model)
    app = create_app(service)
    ip = lan_ip()
    print(f'\nSign Arena  |  model: {service.name}')
    print(f'  This computer : http://localhost:{a.port}')
    if ip:
        print(f'  Same network  : http://{ip}:{a.port}   (camera needs HTTPS there; see README)')
    print('  Press Ctrl+C to stop.\n')
    uvicorn.run(app, host=a.host, port=a.port, log_level='warning', ws_max_size=65536)


if __name__ == '__main__':
    main()
