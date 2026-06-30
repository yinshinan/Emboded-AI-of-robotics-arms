def test_loguru_fallback_exposes_common_logger_methods(tmp_path):
    from loguru import logger

    logger.debug("debug {}", "message")
    logger.info("info {}", "message")
    logger.warning("warning {}", "message")
    logger.error("error {}", "message")
    logger.success("success {}", "message")

    bound_logger = logger.bind(component="test")
    assert bound_logger is logger

    log_file = tmp_path / "fallback.log"
    handler_id = logger.add(str(log_file), level="INFO")
    try:
        logger.info("written to {}", "file")
    finally:
        logger.remove(handler_id)

    assert log_file.exists()
