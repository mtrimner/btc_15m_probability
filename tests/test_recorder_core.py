import unittest

from btc15m_prob.recorder_core import _parse_exchange_second


class RecorderTimestampParsingTests(unittest.TestCase):
    def test_parse_coinbase_heartbeat_current_time_format(self) -> None:
        heartbeat_time = "2023-06-23 20:31:56.121961769 +0000 UTC m=+91717.525857105"

        parsed_second = _parse_exchange_second(heartbeat_time)

        self.assertEqual(parsed_second, 1687552316)


if __name__ == "__main__":
    unittest.main()
