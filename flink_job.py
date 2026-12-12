"""PyFlink Streaming SQL Job for Bilibili Real-Time Community Analytics.

Schema is strictly aligned with ``crawler.py``'s privacy-preserving Kafka payload:
    {
        "room_id": 23755234,
        "user_hash": "anon_4f91a2c8",
        "content": "...",
        "timestamp": 1766746978963,   # Unix epoch milliseconds
        "color": "#FFFFFF"
    }

Computes four streaming aggregations concurrently via a single StatementSet:
  1. Danmaku color distribution (stateful count by color).
  2. Active pseudonymized participant ranking (privacy-preserving user activity).
  3. 1-hour tumbling window traffic monitor (event-time watermarked).
  4. 1-minute tumbling window burst monitor (supports traffic spike telemetry).
"""

import os
from pyflink.table import EnvironmentSettings, TableEnvironment


def main() -> None:
    kafka_broker = os.getenv("KAFKA_BROKER", "kafka:9092")
    kafka_topic = os.getenv("KAFKA_TOPIC", "danmaku_stream")

    env_settings = EnvironmentSettings.in_streaming_mode()
    t_env = TableEnvironment.create(env_settings)
    t_env.get_config().set("pipeline.name", "Bilibili_Community_Health_Flink_Job")

    # 1. Kafka Source Table (schema aligned with crawler.py)
    t_env.execute_sql(
        f"""
        CREATE TABLE danmaku_source (
            room_id BIGINT,
            user_hash STRING,
            content STRING,
            `timestamp` BIGINT,
            color STRING,
            event_time AS TO_TIMESTAMP_LTZ(`timestamp`, 3),
            WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{kafka_topic}',
            'properties.bootstrap.servers' = '{kafka_broker}',
            'properties.group.id' = 'flink_community_health_v2',
            'scan.startup.mode' = 'latest-offset',
            'format' = 'json',
            'json.fail-on-missing-field' = 'false',
            'json.ignore-parse-errors' = 'true'
        )
        """
    )

    # 2. Output Sinks (TaskManager stdout for observable streaming logs)
    t_env.execute_sql(
        """
        CREATE TABLE color_sink (
            color STRING,
            cnt BIGINT
        ) WITH ('connector' = 'print', 'print-identifier' = 'COLOR_STATS')
        """
    )

    t_env.execute_sql(
        """
        CREATE TABLE user_sink (
            user_hash STRING,
            cnt BIGINT
        ) WITH ('connector' = 'print', 'print-identifier' = 'USER_ACTIVITY')
        """
    )

    t_env.execute_sql(
        """
        CREATE TABLE hourly_traffic_sink (
            window_start TIMESTAMP(3),
            window_end TIMESTAMP(3),
            traffic BIGINT
        ) WITH ('connector' = 'print', 'print-identifier' = 'HOURLY_TRAFFIC')
        """
    )

    t_env.execute_sql(
        """
        CREATE TABLE minute_burst_sink (
            window_start TIMESTAMP(3),
            window_end TIMESTAMP(3),
            msg_count BIGINT,
            unique_users BIGINT
        ) WITH ('connector' = 'print', 'print-identifier' = 'MINUTE_BURST')
        """
    )

    # 3. Streaming Queries via StatementSet
    stmt_set = t_env.create_statement_set()

    stmt_set.add_insert(
        "color_sink",
        t_env.sql_query("SELECT color, COUNT(*) AS cnt FROM danmaku_source GROUP BY color"),
    )

    stmt_set.add_insert(
        "user_sink",
        t_env.sql_query("SELECT user_hash, COUNT(*) AS cnt FROM danmaku_source GROUP BY user_hash"),
    )

    stmt_set.add_insert(
        "hourly_traffic_sink",
        t_env.sql_query(
            """
            SELECT
                TUMBLE_START(event_time, INTERVAL '1' HOUR) AS window_start,
                TUMBLE_END(event_time, INTERVAL '1' HOUR) AS window_end,
                COUNT(*) AS traffic
            FROM danmaku_source
            GROUP BY TUMBLE(event_time, INTERVAL '1' HOUR)
            """
        ),
    )

    stmt_set.add_insert(
        "minute_burst_sink",
        t_env.sql_query(
            """
            SELECT
                TUMBLE_START(event_time, INTERVAL '1' MINUTE) AS window_start,
                TUMBLE_END(event_time, INTERVAL '1' MINUTE) AS window_end,
                COUNT(*) AS msg_count,
                COUNT(DISTINCT user_hash) AS unique_users
            FROM danmaku_source
            GROUP BY TUMBLE(event_time, INTERVAL '1' MINUTE)
            """
        ),
    )

    print(f"Submitting PyFlink streaming job against Kafka broker '{kafka_broker}'...")
    stmt_set.execute()


if __name__ == "__main__":
    main()
