"""Bring-your-own image: upload bytes or give a camera image URL. Processed in memory, never stored."""
import ipaddress, socket, urllib.parse, urllib.request
from .feeds import decode, UA

MAX_BYTES = 4_000_000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def check_public_url(url):
    """Reject anything that is not a plain http(s) URL to a public IP (SSRF guard)."""
    p = urllib.parse.urlparse(url)
    if p.scheme not in ('http', 'https') or not p.hostname:
        raise ValueError('Only http(s) image URLs are allowed')
    if p.port not in (None, 80, 443):
        raise ValueError('Only ports 80 and 443 are allowed')
    for info in socket.getaddrinfo(p.hostname, p.port or 443, proto=socket.IPPROTO_TCP):
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError('That address is not a public host')
    return url


def fetch_image(url, timeout=10):
    check_public_url(url)
    opener = urllib.request.build_opener(NoRedirect)  # a redirect could point at a private host
    try:
        r = opener.open(urllib.request.Request(url, headers=UA), timeout=timeout)
    except urllib.error.HTTPError as e:
        raise ValueError(f'The camera URL answered HTTP {e.code} (redirects are not followed)')
    ctype = r.headers.get('content-type', '')
    if not ctype.startswith('image/'):
        raise ValueError('The URL did not return an image (need a JPEG/PNG snapshot URL)')
    b = r.read(MAX_BYTES + 1)
    if len(b) > MAX_BYTES:
        raise ValueError('Image is larger than 4 MB')
    return decode(b)
