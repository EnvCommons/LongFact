from openreward.environments import Server

from longfact import LongFactEnvironment

if __name__ == "__main__":
    Server([LongFactEnvironment]).run()
