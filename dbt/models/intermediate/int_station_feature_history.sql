{% set tolerance = "interval '" ~ var('label_tolerance_seconds') ~ " seconds'" %}

with observations as (
    select
        *,
        event_timestamp + interval '15 minutes' as target_at
    from {{ ref('stg_training_observations') }}
),

-- the closest reports on either side of the target time
neighbours as (
    select
        observations.*,
        earlier.available_bikes as earlier_bikes,
        observations.target_at - earlier.event_timestamp as earlier_gap,
        later.available_bikes as later_bikes,
        later.event_timestamp - observations.target_at as later_gap
    from observations
    asof left join observations as earlier
        on observations.station_id = earlier.station_id
        and observations.target_at >= earlier.event_timestamp
    asof left join observations as later
        on observations.station_id = later.station_id
        and observations.target_at <= later.event_timestamp
)

select
    station_id,
    event_timestamp,
    cast(epoch(event_timestamp) as bigint) as feature_observed_at,
    cast(extract(hour from event_timestamp) as bigint) as hour_utc,
    cast(extract(isodow from event_timestamp) - 1 as bigint) as day_of_week,
    available_bikes,
    available_docks,
    capacity,
    cast(available_bikes as double) / capacity as availability_ratio,
    cast(
        case
            when earlier_gap <= {{ tolerance }}
                and (later_gap is null or earlier_gap <= later_gap)
                then earlier_bikes
            when later_gap <= {{ tolerance }}
                then later_bikes
        end as double
    ) as target_available_bikes_15m,
    source_name
from neighbours
