"""shop.py - a tiny bookstore backend with a flaky network. PROVIDED: do not edit.

`unreliable` runs a call on the 'server' and then, on every 4th call, loses the response (TimeoutError). The side
effect HAS happened. `retry` calls again, like an agent framework or a durable-execution engine would.
"""
class Shop:
    def __init__(self):
        self.charges = []       # (order_id, book, qty): every time a customer is charged
        self.results = {}       # place for idempotency keys -> stored result (you decide how to use it)
        self.calls = 0
    def charge(self, book, qty):
        oid = f"ORD-{len(self.charges) + 1:04d}"
        self.charges.append((oid, book, qty))
        return oid

def unreliable(shop, fn, *a, **kw):
    shop.calls += 1
    result = fn(*a, **kw)                      # the server did the work...
    if shop.calls % 4 == 0:
        raise TimeoutError("response lost")    # ...but the client never hears about it
    return result

def retry(shop, fn, *a, tries=3, **kw):
    last = None
    for _ in range(tries):
        try:
            return unreliable(shop, fn, *a, **kw)
        except TimeoutError as e:
            last = e
    raise last
