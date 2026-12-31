# AtomicAgent Hook System Example

This example demonstrates the powerful hook system integration in AtomicAgent, which leverages Instructor's hook system for comprehensive monitoring, error handling, and intelligent retry mechanisms.

## Features Demonstrated

- **🔍 Comprehensive Monitoring**: Track all aspects of agent execution
- **🛡️ Robust Error Handling**: Graceful handling of validation and completion errors
- **🔄 Intelligent Retry Patterns**: Implement smart retry logic based on error context
- **📊 Performance Metrics**: Monitor response times, success rates, and error patterns
- **🔧 Easy Debugging**: Detailed error information and execution flow visibility
- **⚡ Zero Overhead**: Hooks only execute when registered and enabled

## Getting Started

1. Clone the main Atomic Agents repository:
   ```bash
   git clone https://github.com/eigenwise/atomic-agents
   ```

2. Navigate to the hooks-example directory:
   ```bash
   cd atomic-agents/atomic-examples/hooks-example
   ```

3. Install the dependencies using uv:
   ```bash
   uv sync
   ```

4. Create a `.env` file in the `hooks-example` directory with your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_openai_api_key
   ```

5. Run the example:
   ```bash
   uv run python hooks_example/main.py
   ```

The second part asks for values that don't fit the schema, so you'll see validation errors, Instructor asking again, and
`Handled error` at the end. That's what it's for: the hooks count each one, and the table shows them.

## What This Example Shows

The example demonstrates several key hook system patterns:

### Basic Hook Registration
- Simple parse error logging
- Completion monitoring and metrics collection

### Advanced Error Handling
- Comprehensive validation error analysis
- Counting Instructor's retries, with the reason for each
- Error isolation to prevent hook failures from disrupting execution

### Performance Monitoring
- Response time tracking
- Success rate calculation
- Error pattern analysis

### Real-World Scenarios
- Handling malformed responses
- Seeing API and network errors as they happen

## Key Benefits

This hook system implementation provides:

1. **Full Instructor Integration**: All Instructor hook events are supported
2. **Backward Compatibility**: Existing AtomicAgent code works unchanged
3. **Error Context**: Rich error information for intelligent decision making
4. **Performance Insights**: Detailed metrics for optimization
5. **Production Ready**: Robust error handling suitable for production use

## Hook Events Supported

- `parse:error` - Triggered on Pydantic validation failures
- `completion:kwargs` - Before API calls are made
- `completion:response` - After API responses are received
- `completion:error` - On API or network errors

## GitHub Issue Resolution

This example demonstrates the complete resolution of GitHub issue #173, showing how the AtomicAgent hook system enables:

- ✅ Parse error hooks triggering on validation failures
- ✅ Comprehensive error context for retry mechanisms
- ✅ Full Instructor hook event support
- ✅ 100% backward compatibility
- ✅ Robust error isolation

## Next Steps

After running this example, you can:

1. Experiment with different hook combinations
2. Implement custom retry strategies
3. Add your own monitoring and alerting logic
4. Explore integration with observability platforms
