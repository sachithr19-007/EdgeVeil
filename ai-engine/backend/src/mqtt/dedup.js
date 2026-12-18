export class MessageDeduplicator {
  constructor(windowSeconds = 60, maxEntries = 1000, clock = null) {
    if (windowSeconds <= 0) throw new Error("window_seconds must be positive.");
    if (maxEntries < 1) throw new Error("max_entries must be at least 1.");
    this.windowSeconds = windowSeconds;
    this.maxEntries = maxEntries;
    this.clock = clock || (() => Date.now() / 1000);
    this.entries = new Map();
    this.duplicates = 0;
  }

  _expire(now) {
    const cutoff = now - this.windowSeconds;
    for (const [key, seenAt] of this.entries) {
      if (seenAt >= cutoff) break;
      this.entries.delete(key);
    }
  }

  seen(key) {
    const now = this.clock();
    this._expire(now);
    if (this.entries.has(key)) {
      this.duplicates += 1;
      return true;
    }
    this.entries.set(key, now);
    while (this.entries.size > this.maxEntries) {
      const firstKey = this.entries.keys().next().value;
      this.entries.delete(firstKey);
    }
    return false;
  }

  clear() {
    this.entries.clear();
    this.duplicates = 0;
  }

  get size() {
    this._expire(this.clock());
    return this.entries.size;
  }
}
