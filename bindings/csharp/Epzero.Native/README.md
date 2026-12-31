# `Epzero.Native` — .NET 8 SDK for Epzero

Safe, `IDisposable` C#/.NET 8 bindings over Epzero's stable C11 ABI (`epzero_c.h`).

## Usage

Set `EPZERO_C_LIB` (path to `epzero_c.dll` / `libepzero_c.so` / `libepzero_c.dylib`) or `EPZERO_LIB_DIR`, or place the native library next to your application binary.

```csharp
using Epzero.Native;

using var store = EpzeroStore.Open("./my-store", dim: 4, EpzeroMetric.Cosine);
store.UpsertBatch(
    labels: [1, 2],
    vectors: [1f, 0f, 0f, 0f, 0.95f, 0.3f, 0f, 0f],
    texts: ["checkout error E-1042", "overview doc"],
    metadatasJson: ["{\"lang\":\"en\"}", "{\"lang\":\"en\"}"]);

var hits = store.SearchHybrid([0.95f, 0.3f, 0f, 0f], "E-1042", k: 2, vecWeight: 1.0, textWeight: 2.0);
Console.WriteLine($"Top hit: {hits[0].Label} (score={hits[0].Score:F4})");
```

## Pack NuGet Package

```bash
dotnet pack bindings/csharp/Epzero.Native/Epzero.Native.csproj -c Release
```
