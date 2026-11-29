"""Latest-only visual snapshots; internal Nav2 costmap timing is unchanged."""

GLOBAL_TOPIC = '/navigation/display/global_costmap'
SOURCE_TOPIC = '/global_costmap/costmap'
PERIOD = 5.0


class SnapshotRelay:
    """Retain one pending message, forward first immediately and then at most .2Hz.

    No cell, header, resolution or timestamp is changed. The caller's output
    publisher uses TRANSIENT_LOCAL so a reconnect sees its retained snapshot.
    Navigation consumers keep subscribing to SOURCE_TOPIC, never this relay.
    """
    def __init__(self, publish, period=PERIOD):
        self.publish, self.period = publish, float(period)
        self.pending = None
        self.last_published = None

    def offer(self, message, now):
        self.pending = message
        self.tick(now)

    def tick(self, now):
        if self.pending is None:
            return False
        if self.last_published is not None and now-self.last_published < self.period:
            return False
        message, self.pending = self.pending, None
        self.publish(message)
        self.last_published = now
        return True
