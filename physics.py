"""6-DOF rigid bodies in SI units. Body X is forward, Y right and Z up."""

from dataclasses import dataclass
from itertools import combinations
from math import atan2, cos, pi, sin, sqrt

from pygame import Vector3 as V


DT = 1 / 120
PULSE_SPEED = 84.0
PULSE_MASS = 1.3
AXES = (V(1, 0, 0), V(0, 1, 0), V(0, 0, 1))


@dataclass(frozen=True)
class Rotation:
    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    @classmethod
    def from_vector(cls, rotation):
        angle = rotation.length()
        factor = sin(angle / 2) / angle if angle > 1e-10 else 0.5
        return cls(cos(angle / 2), *(rotation * factor))

    def advance(self, world_rotation):
        a = self.from_vector(world_rotation)
        w = a.w * self.w - a.x * self.x - a.y * self.y - a.z * self.z
        x = a.w * self.x + a.x * self.w + a.y * self.z - a.z * self.y
        y = a.w * self.y - a.x * self.z + a.y * self.w + a.z * self.x
        z = a.w * self.z + a.x * self.y - a.y * self.x + a.z * self.w
        norm = sqrt(w * w + x * x + y * y + z * z)
        return Rotation(w / norm, x / norm, y / norm, z / norm)

    def world(self, vector):
        axis = V(self.x, self.y, self.z)
        offset = 2 * axis.cross(vector)
        return vector + self.w * offset + axis.cross(offset)

    def local(self, vector):
        axis = V(-self.x, -self.y, -self.z)
        offset = 2 * axis.cross(vector)
        return vector + self.w * offset + axis.cross(offset)


def multiply(matrix, vector):
    return V(*(row.dot(vector) for row in matrix))


def inverse(matrix):
    a, b, c = matrix
    x, y, z = b.cross(c), c.cross(a), a.cross(b)
    determinant = a.dot(x)
    return tuple(V(x[i], y[i], z[i]) / determinant for i in range(3))


@dataclass(frozen=True)
class Module:
    label: str
    center: tuple
    extent: tuple
    radius: float
    mass: float
    hp: int

    def tensor(self, center):
        offset = V(self.center) - center
        size = V(self.extent)
        # Uniform ellipsoid at the module's center, shifted by the parallel-axis theorem.
        rows = tuple(-self.mass * offset[i] * offset for i in range(3))
        for i, row in enumerate(rows):
            row[i] += self.mass * ((size.length_squared() - size[i] ** 2) / 5 + offset.length_squared())
        return rows


MODULES = {
    'core': Module('Core', (0, 0, 0), (1.02, .99, .67), 1.03, 430, 9),
    'port': Module('Port booster', (-.45, -1.82, .05), (.86, .55, .57), .80, 176, 3),
    'stbd': Module('Starboard booster', (-.45, 1.82, .05), (.86, .55, .57), .80, 176, 3),
    'nose': Module('Nose and cannon', (1.85, 0, .07), (.78, .64, .46), .77, 139, 4),
    'tail': Module('Tail assembly', (-1.76, 0, -.06), (.63, .66, .54), .65, 101, 3),
}


@dataclass(frozen=True)
class Thruster:
    key: str
    label: str
    part: str
    mount: tuple
    force: tuple


JETS = (
    Thruster('1', 'Port forward', 'port', (-1.29, -1.82, .05), (1720, 0, 0)),
    Thruster('2', 'Stbd forward', 'stbd', (-1.29, 1.82, .05), (1720, 0, 0)),
    Thruster('3', 'Port reverse', 'port', (.39, -1.82, .05), (-1500, 0, 0)),
    Thruster('4', 'Stbd reverse', 'stbd', (.39, 1.82, .05), (-1500, 0, 0)),
    Thruster('5', 'Nose right', 'nose', (1.85, -.62, .03), (0, 1080, 0)),
    Thruster('6', 'Nose left', 'nose', (1.85, .62, .03), (0, -1080, 0)),
    Thruster('7', 'Tail right', 'tail', (-1.76, -.58, .03), (0, 1080, 0)),
    Thruster('8', 'Tail left', 'tail', (-1.76, .58, .03), (0, -1080, 0)),
    Thruster('9', 'Nose up', 'nose', (1.85, 0, -.39), (0, 0, 1050)),
    Thruster('0', 'Nose down', 'nose', (1.85, 0, .51), (0, 0, -1050)),
    Thruster('-', 'Tail up', 'tail', (-1.76, 0, -.54), (0, 0, 1050)),
    Thruster('=', 'Tail down', 'tail', (-1.76, 0, .46), (0, 0, -1050)),
    Thruster('U', 'Port up', 'port', (-.45, -1.82, -.48), (0, 0, 970)),
    Thruster('I', 'Port down', 'port', (-.45, -1.82, .58), (0, 0, -970)),
    Thruster('O', 'Stbd up', 'stbd', (-.45, 1.82, -.48), (0, 0, 970)),
    Thruster('P', 'Stbd down', 'stbd', (-.45, 1.82, .58), (0, 0, -970)),
)
MUZZLE = V(2.76, 0, .07)


class Body:
    def __init__(self, position, orientation):
        self.position = V(position)
        self.orientation = orientation
        self.velocity = V()
        self.momentum = V()  # World-frame angular momentum, about this body's center.

    def properties(self, keys, center):
        modules = [MODULES[key] for key in keys]
        tensors = [module.tensor(center) for module in modules]
        self.mass = sum(module.mass for module in modules)
        self.tensor = tuple(sum(rows, V()) for rows in zip(*tensors))
        self.inverse_tensor = inverse(self.tensor)

    def inverse_inertia(self, world_vector, orientation=None):
        basis = orientation or self.orientation
        return basis.world(multiply(self.inverse_tensor, basis.local(world_vector)))

    @property
    def omega(self):
        return self.inverse_inertia(self.momentum)

    def set_omega(self, world_omega):
        basis = self.orientation
        self.momentum = basis.world(multiply(self.tensor, basis.local(world_omega)))

    def velocity_at(self, position):
        return self.velocity + self.omega.cross(position - self.position)

    def impulse(self, impulse, position):
        self.velocity += impulse / self.mass
        self.momentum += (position - self.position).cross(impulse)

    def integrate(self, local_force, local_torque):
        middle = self.orientation.advance(self.omega * (0.5 * DT))
        torque = middle.world(local_torque)
        omega = self.inverse_inertia(self.momentum + torque * (.5 * DT), middle)
        acceleration = middle.world(local_force) / self.mass
        self.position += (self.velocity + .5 * DT * acceleration) * DT
        self.velocity += acceleration * DT
        self.momentum += torque * DT
        self.orientation = self.orientation.advance(omega * DT)


class Ship(Body):
    def __init__(self, position, orientation, side):
        super().__init__(position, orientation)
        self.side = side
        self.center = V()
        self.armor = {key: module.hp for key, module in MODULES.items()}
        self.active = set()
        self.cooldown = 0.0
        self.rebalance(V())

    @property
    def alive(self):
        return 'core' in self.armor

    def world(self, position):
        return self.position + self.orientation.world(V(position) - self.center)

    def rebalance(self, omega):
        mass = sum(MODULES[key].mass for key in self.armor)
        center = sum((V(MODULES[key].center) * MODULES[key].mass for key in self.armor), V()) / mass
        position = self.world(center)
        self.velocity += omega.cross(position - self.position)
        self.position = position
        self.center = center
        self.properties(self.armor, center)
        self.set_omega(omega)

    def toggle(self, index):
        if index in self.active:
            self.active.remove(index)
        elif JETS[index].part in self.armor:
            self.active.add(index)

    def wrench(self, index):
        jet = JETS[index]
        force = V(jet.force)
        return force, (V(jet.mount) - self.center).cross(force)

    def step(self):
        force, torque = V(), V()
        for index in sorted(self.active):
            f, t = self.wrench(index)
            force += f
            torque += t
        self.integrate(force, torque)
        self.cooldown = max(0, self.cooldown - DT)

    def detach(self, key):
        keys = tuple(self.armor) if key == 'core' else (key,)
        omega = self.omega
        debris = [Fragment(self, part, omega) for part in keys]
        for part in keys:
            del self.armor[part]
        self.active = {index for index in self.active if JETS[index].part in self.armor}
        if self.alive:
            self.rebalance(omega)
        return debris

    def fire(self):
        if 'nose' not in self.armor or self.cooldown > 0:
            return None
        self.cooldown = .245
        point = self.world(MUZZLE)
        muzzle_velocity = self.orientation.world(V(PULSE_SPEED, 0, 0))
        pulse = Pulse(point, self.velocity_at(point) + muzzle_velocity, self.side)
        self.impulse(-PULSE_MASS * muzzle_velocity, point)
        return pulse


class Fragment(Body):
    def __init__(self, ship, key, omega):
        center = V(MODULES[key].center)
        super().__init__(ship.world(center), ship.orientation)
        self.side = ship.side
        self.key = key
        self.velocity = ship.velocity + omega.cross(self.position - ship.position)
        self.properties((key,), center)
        self.set_omega(omega)


@dataclass
class Pulse:
    position: V
    velocity: V
    side: int
    age: float = 0.0


@dataclass
class Collider:
    body: Body
    key: str
    old: V

    @property
    def center(self):
        if isinstance(self.body, Ship):
            return self.body.world(MODULES[self.key].center)
        return self.body.position


def fraction_of_hit(start, end, radius):
    delta = end - start
    c = start.length_squared() - radius * radius
    if c <= 0:
        return 0.0
    a, b = delta.length_squared(), start.dot(delta)
    discriminant = b * b - a * c
    if a == 0 or b >= 0 or discriminant < 0:
        return None
    fraction = (-b - sqrt(discriminant)) / a
    return fraction if fraction <= 1 else None


def resolve_contact(a, b):
    first, second = a.body, b.body
    if first is second:
        return
    first_center, second_center = a.center, b.center
    delta = second_center - first_center
    r1, r2 = MODULES[a.key].radius, MODULES[b.key].radius
    distance = delta.length()
    overlap = r1 + r2 - distance
    if overlap <= 0:
        return
    normal = delta / distance if distance > 1e-8 else V(0, 0, 1)
    point = first_center + normal * (r1 - overlap * .5)
    speed = (second.velocity_at(point) - first.velocity_at(point)).dot(normal)
    inverse_mass = 1 / first.mass + 1 / second.mass
    if speed < 0:
        a_axis = (point - first.position).cross(normal)
        b_axis = (point - second.position).cross(normal)
        resistance = inverse_mass + a_axis.dot(first.inverse_inertia(a_axis)) + b_axis.dot(second.inverse_inertia(b_axis))
        push = normal * (-1.22 * speed / resistance)
        first.impulse(-push, point)
        second.impulse(push, point)
    correction = normal * (.63 * max(0, overlap - .018) / inverse_mass)
    first.position -= correction / first.mass
    second.position += correction / second.mass


def allocate(ship, force, torque):
    def cost(f, t, active):
        return f.length_squared() / 2200 ** 2 + t.length_squared() / 1800 ** 2 + .032 * len(active)

    groups = []
    for start in range(0, len(JETS), 4):
        options = [(V(), V(), set())]
        for index in range(start, start + 4):
            if JETS[index].part in ship.armor:
                f, t = ship.wrench(index)
                options += [(old_f + f, old_t + t, active | {index}) for old_f, old_t, active in options]
        groups.append(options)
    previous = [options[0] for options in groups]
    remaining_f, remaining_t = -force, -torque
    for _ in range(3):
        for i, options in enumerate(groups):
            old_f, old_t, _ = previous[i]
            residual_f, residual_t = remaining_f - old_f, remaining_t - old_t
            chosen = min(options, key=lambda item: cost(residual_f + item[0], residual_t + item[1], item[2]))
            previous[i] = chosen
            remaining_f, remaining_t = residual_f + chosen[0], residual_t + chosen[1]
    return set().union(*(active for _, _, active in previous))


def limited(vector, limit):
    length = vector.length()
    return vector * (limit / length) if length > limit else vector


class Match:
    def __init__(self, practice=False):
        self.practice = practice
        player_orientation = Rotation() if practice else Rotation.from_vector(V(0, -.025, .035))
        self.player = Ship((0, 0, 0), player_orientation, 0)
        enemy_orientation = Rotation.from_vector(V(0, 0, pi if practice else -3.06))
        self.enemy = Ship((38, 1.82, .02 if practice else 3.4), enemy_orientation, 1)
        if not practice:
            self.enemy.velocity = V(-.4, -.65, .25)
        self.ships = (self.player, self.enemy)
        self.fragments = []
        self.pulses = []
        self.effects = []
        self.events = []
        self.elapsed = 0.0
        self.finished = None
        self.next_decision = 0.0
        self.next_rival_shot = 0.0
        self.shots_fired = [0, 0]
        self.force_error = V()
        self.torque_error = V()

    def colliders(self):
        return [Collider(ship, key, ship.world(MODULES[key].center)) for ship in self.ships for key in ship.armor] + [
            Collider(fragment, fragment.key, V(fragment.position)) for fragment in self.fragments
        ]

    def fire(self, ship):
        pulse = ship.fire()
        if pulse:
            self.pulses.append(pulse)
            self.shots_fired[ship.side] += 1

    def hit(self, pulse, collider, point):
        ship = collider.body
        ship.impulse(PULSE_MASS * (pulse.velocity - ship.velocity_at(point)), point)
        self.effects.append((point, self.elapsed, False))
        if isinstance(ship, Ship):
            key = collider.key
            ship.armor[key] -= 1
            if ship.armor[key] <= 0:
                new = ship.detach(key)
                self.fragments.extend(new)
                self.events.append((self.elapsed, ship.side, key))
                self.effects.append((point, self.elapsed, True))
                return [Collider(part, part.key, V(part.position)) for part in new]
        return []

    def step(self, fire=False):
        self.elapsed += DT
        if self.finished is None:
            if fire:
                self.fire(self.player)
            if not self.practice and self.elapsed > 3.0:
                self.pilot()
        colliders = self.colliders()
        for ship in self.ships:
            if ship.alive:
                ship.step()
        for part in self.fragments:
            part.integrate(V(), V())
        remaining = []
        for pulse in self.pulses:
            end = pulse.position + pulse.velocity * DT
            earliest, target = 2.0, None
            for collider in colliders:
                body = collider.body
                if isinstance(body, Ship) and (collider.key not in body.armor or (pulse.side == body.side and pulse.age < .07)):
                    continue
                fraction = fraction_of_hit(pulse.position - collider.old, end - collider.center, MODULES[collider.key].radius)
                if fraction is not None and fraction < earliest:
                    earliest, target = fraction, collider
            if target:
                colliders.extend(self.hit(pulse, target, pulse.position.lerp(end, earliest)))
            else:
                pulse.position = end
                pulse.age += DT
                if pulse.age < 3.2:
                    remaining.append(pulse)
        self.pulses = remaining
        for a, b in combinations(self.colliders(), 2):
            resolve_contact(a, b)
        self.effects = [effect for effect in self.effects if self.elapsed - effect[1] < .7]
        if self.finished is None and not all(ship.alive for ship in self.ships):
            self.finished = self.elapsed
            self.pulses.clear()
            for ship in self.ships:
                ship.active.clear()

    def pilot(self):
        ship, target = self.enemy, self.player
        offset = target.position - ship.world(MUZZLE)
        distance = max(offset.length(), .01)
        closing = target.velocity - ship.velocity
        local_aim = ship.orientation.local(offset + closing * (distance / PULSE_SPEED))
        lateral = V(0, local_aim.y, local_aim.z)
        angle = atan2(lateral.length(), local_aim.x)
        if (self.elapsed >= self.next_rival_shot and ship.cooldown == 0 and 'nose' in ship.armor
                and local_aim.x > 0 and lateral.length() < 1.02 and distance < 110):
            self.fire(ship)
            self.next_rival_shot = self.elapsed + .63
        if self.elapsed < self.next_decision:
            return
        self.next_decision = self.elapsed + 3 * DT - 1e-9
        turn_axis = AXES[0].cross(lateral)
        if turn_axis.length_squared() > 1e-8:
            turn_axis.normalize_ip()
        elif local_aim.x < 0:
            turn_axis = V(0, 0, 1)
        omega = ship.orientation.local(ship.omega)
        requested_accel = limited(13 * angle * turn_axis - 7 * omega, 2.7)
        torque = multiply(ship.tensor, requested_accel)
        radial = offset / distance
        strafe = radial.cross(V(0, 0, 1)) * 2.1 + V(0, 0, .55)
        speed = max(-6, min(8, (distance - 27) * .46))
        force = ship.orientation.local((closing + strafe + radial * speed) * (ship.mass * .68))
        force = limited(force, 2600) + self.force_error
        torque += self.torque_error
        ship.active = allocate(ship, force, torque)
        # Carry the unserved wrench into the next decision so short binary pulses
        # can produce an average command below one jet's continuous output.
        for index in sorted(ship.active):
            f, t = ship.wrench(index)
            force -= f
            torque -= t
        self.force_error = limited(force, 2200)
        self.torque_error = limited(torque, 2400)

    def positions(self):
        return tuple(ship.position if ship.alive else next(
            part.position for part in self.fragments if part.side == ship.side and part.key == 'core'
        ) for ship in self.ships)
