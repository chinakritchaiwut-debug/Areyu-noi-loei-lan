"""042. Prior-hour net move against the dominant squared-return side."""
import numpy as np
from .efficient_turn import verify
from .retest import screen


def signal(x, k):
    c = np.log(x.close.shift())
    r = c.diff()
    net = c.diff(12)
    down = r.clip(upper=0).pow(2).rolling(12).sum()
    up = r.clip(lower=0).pow(2).rolling(12).sum()
    total = down + up
    opposite = down.where(net > 0, up)
    ok = x.ready & (total > 0) & (100 * opposite >= k * total)
    return np.sign(net).where(ok, 0).astype(int)


if __name__ == "__main__":
    screen("042",signal,[60,65,70],"SV",verify)
