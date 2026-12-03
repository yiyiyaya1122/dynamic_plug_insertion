def velocity_command(feedforward, estimate, velocity, age, position):
    if feedforward:
        return 4.0 * (estimate + velocity * age - position) + velocity
    return 4.0 * (estimate - position)
