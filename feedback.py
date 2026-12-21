"""Small, symmetric D1H action correction using only the current policy input."""
import torch

# Previous leg/wheel weights, wheel common gain, steering gain, pitch rate,
# gravity x, command gain, wheel bias, hip/thigh/calf feedback from pitch rate.
INITIAL = [.25, -.30, 0., 0., 0., 0., 0., 0., 0., 0., 0.]
SCALE = [.10, .10, .035, .06, .30, .10, .065, .035, .12, .15, .15]
LOW = [-.1, -.65, -.25, -.35, -2., -.6, -.45, -.2, -.8, -1., -1.]
HIGH = [.65, .2, .25, .35, 2., .6, .45, .2, .8, 1., 1.]


def correct(obs, mean, coeff):
    """obs is the unnormalised latest frame. coeff can vary by environment."""
    leg, wheel, gain, steer, rate, tilt, cmd, bias, hip, thigh, calf = coeff.unbind(-1)
    left, right = mean[:, 3], mean[:, 7]
    pitch = obs[:, 1]
    common = gain * (left + right) * .5 + rate * pitch + tilt * obs[:, 3] + cmd * obs[:, 6] + bias
    diff = steer * (left - right) * .5
    offset = torch.stack((hip*pitch, thigh*pitch, calf*pitch, common+diff,
                          -hip*pitch, thigh*pitch, calf*pitch, common-diff), dim=-1)
    blend = torch.stack((leg, leg, leg, wheel)*2, dim=-1)
    return torch.lerp(mean, obs[:, -8:], blend) + offset
