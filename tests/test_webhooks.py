import httpx

from tracemark.infrastructure.webhooks import (
    WebhookDispatcher,
    sign_webhook_payload,
    verify_webhook_signature,
)


def test_webhook_hmac_signing_and_dispatch():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.content
        captured["sig"] = request.headers.get("X-TraceMark-Signature", "")
        captured["event"] = request.headers.get("X-TraceMark-Event", "")
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dispatcher = WebhookDispatcher("https://hooks.example.com/tracemark", secret="whsec_test_999", client=client)

    status = dispatcher.send("key.revoked", {"issuer_id": "iss_123", "key_id": "key_456"})
    assert status == 200
    assert captured["event"] == "key.revoked"
    assert verify_webhook_signature(captured["body"], "whsec_test_999", captured["sig"]) is True
    assert verify_webhook_signature(captured["body"], "wrong_secret", captured["sig"]) is False
    assert sign_webhook_payload(b"{}", "abc").startswith("sha256=")
