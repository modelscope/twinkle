# Notifier

The notifier component provides a pluggable notification system for sending alerts during training. When an exception happens or a training event needs attention, the notifier delivers the message to an external channel (such as a DingTalk webhook).

## Basic interface

```python
from twinkle.notifier import Notifier

class Notifier:
    def __call__(self, message: str):
        """Send a notification message"""
        ...

    def to_dict(self) -> dict:
        """Serialize (for checkpoint save/restore)"""
        ...

    @classmethod
    def from_dict(cls, data: dict) -> Notifier:
        """Restore from serialized data"""
        ...
```

## DingNotifier (DingTalk notifications)

Sends notifications to a DingTalk custom robot webhook.

```python
from twinkle.notifier import DingNotifier

notifier = DingNotifier(
    ding_url='https://oapi.dingtalk.com/robot/send?access_token=xxx',
    secret='SECxxxxxxx',  # optional: signature mode
    timeout=5.0,
)

# Send a message
notifier("### 训练完成\n\n- Steps: 1000\n- Loss: 0.25")
```

**Parameters:**
- `ding_url`: the full DingTalk webhook URL (including the access_token)
- `secret`: optional signing key (signature-mode robot)
- `timeout`: HTTP request timeout in seconds (default 5.0)

Messages are sent in DingTalk **Markdown** format. The first heading line is extracted automatically as the chat preview title.

## Exception notifications

Twinkle provides automatic exception notifications with deduplication:

```python
from twinkle.notifier import notify_exception

# Automatically sends a formatted exception message
# Only one rank sends per unique exception (prevents message flooding)
try:
    model.forward_backward(batch)
except Exception as e:
    notify_exception(notifier, context='forward_backward', exc=e, name='sft_train')
```

The notification contains:
- Exception type and message
- Full stack trace
- Runtime metadata (rank, PID, host name)
- Deduplication: only one notification is sent per unique exception across all ranks

## Custom notifiers

Subclass `Notifier` to create a custom notifier:

```python
from twinkle.notifier import Notifier

class SlackNotifier(Notifier):
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    def __call__(self, message: str):
        import requests
        requests.post(self.webhook_url, json={'text': message})

    def to_dict(self):
        return {'class': 'SlackNotifier', 'webhook_url': self.webhook_url}

    @classmethod
    def _from_dict_impl(cls, data):
        return cls(webhook_url=data['webhook_url'])
```

> Notifiers are registered automatically through `__init_subclass__`, so `Notifier.from_dict()` can restore any subclass by class name.
