import os, sys, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from streetsense.byo import check_public_url

@pytest.mark.parametrize('u', ['http://127.0.0.1/a', 'http://localhost/a', 'http://169.254.169.254/latest', 'http://10.0.0.5/x',
                               'file:///etc/passwd', 'ftp://example.com/a', 'http://example.com:8080/a', 'http://[::1]/a'])
def test_blocks_non_public_or_odd_urls(u):
    with pytest.raises(ValueError):
        check_public_url(u)
