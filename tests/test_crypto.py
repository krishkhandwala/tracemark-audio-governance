from tracemark.infrastructure.crypto.ed25519 import Ed25519RecordSigner


def test_ed25519_sign_and_verify():
    signer = Ed25519RecordSigner.generate()
    record = b'{"asset_id":"asset_123","issuer_id":"issuer_123"}'
    signature = signer.sign(record)
    assert Ed25519RecordSigner.verify(record, signature, signer.public_key_bytes())
    assert not Ed25519RecordSigner.verify(record + b" ", signature, signer.public_key_bytes())
