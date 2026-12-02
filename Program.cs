using Microsoft.Azure.Functions.Worker.Builder;
using Microsoft.Extensions.Hosting;

// Azure Functions isolated worker (.NET 10).
// Logs des Workers werden ueber den Functions-Host an Application Insights weitergeleitet.
var builder = FunctionsApplication.CreateBuilder(args);

builder.Build().Run();
