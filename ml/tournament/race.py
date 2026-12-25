"""Independent ghost lanes share track geometry and fixed-step game physics."""
from game.sensors import observe
from game.session import RaceSession, SAMPLE_INTERVAL, STEP, STEPS_PER_SAMPLE


class NoRecording:
    def log(self, sample):
        pass


class Lane:
    def __init__(self, track):
        self.session = RaceSession(track, NoRecording())
        self.steps = 0
        self.speed_sum = 0.
        self.sample_speed = 0.
        self.previous = (0, 0)

    def decision(self, policy):
        car = self.session.car
        obs = observe(self.session.track, car)
        obs.update(acceleration=round((car.speed-self.sample_speed)/SAMPLE_INTERVAL, 3),
                   previous_steering=self.previous[0], previous_throttle=self.previous[1])
        return policy.act(obs)

    def advance(self, controls):
        if self.session.lap_times:
            return
        self.sample_speed = self.session.car.speed
        self.previous = (controls.steering, controls.throttle)
        for _ in range(STEPS_PER_SAMPLE):
            self.steps += 1
            finished = self.session.advance(controls)
            self.speed_sum += abs(self.session.car.speed)
            if finished:
                break

    def result(self):
        session = self.session
        return dict(track=session.track.track_id, laps=len(session.lap_times),
                    completed=bool(session.lap_times), seconds=self.steps*STEP,
                    progress=len(session.lap_times)+session.laps.travelled,
                    mean_speed=self.speed_sum/max(1, self.steps), collisions=session.collisions)
