class WrongClientError(TypeError, AssertionError):
    """
    An agent or a decision was run with the other kind of client than it has.

    2.17.0 raised an AssertionError here, so code that catches that one keeps working until 3.0.
    """
