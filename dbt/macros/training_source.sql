{% macro training_source() %}
  {% set source_name = var('training_source') %}
  {% if source_name == 'synthetic' %}
    read_parquet('{{ env_var("BIKE_SYNTHETIC_RAW_HISTORY_PATH") }}')
  {% elif source_name == 'collected' %}
    {# every poll repeats a station's last report until it changes, and a few stations
       report more bikes or docks than their capacity #}
    (
      select *
      from delta_scan('{{ env_var("BIKE_OBSERVATIONS_URI") }}')
      where num_bikes_available between 0 and capacity
        and num_docks_available between 0 and capacity
      qualify row_number() over (
        partition by station_id, last_reported
        order by source_updated_at desc
      ) = 1
    )
  {% else %}
    {{ exceptions.raise_compiler_error(
      "training_source must be 'synthetic' or 'collected', got: " ~ source_name
    ) }}
  {% endif %}
{% endmacro %}
