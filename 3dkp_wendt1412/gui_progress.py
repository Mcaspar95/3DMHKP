"""Bounded, nonblocking progress delivery from search workers to Tk."""
import threading
import time


class SnapshotPublisher:
    def __init__(self, events, clock=time.monotonic):
        self.events=events;self.clock=clock
        self.last_packing=None;self.last_status=None;self.rendered=None
        self.lock=threading.Lock();self.pending_status=False;self.latest=None

    def take_status(self):
        with self.lock:
            value=self.latest;self.latest=None;self.pending_status=False
            return value

    def __call__(self, solution):
        now=self.clock()
        if ((self.rendered is not None and not self.rendered.is_set()) or
                (self.last_packing is not None and now-self.last_packing<1.)):
            if self.last_status is None or now-self.last_status>=.1:
                with self.lock:
                    self.latest=solution
                    if not self.pending_status:
                        self.pending_status=True
                        self.events.put(('latest_status',self))
                self.last_status=now
            return
        self.last_packing=now;self.rendered=threading.Event()
        self.events.put(('solution',(solution,self.rendered)))
