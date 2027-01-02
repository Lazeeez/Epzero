using System.Runtime.InteropServices;

namespace Epzero.Native;

public enum EpzeroMetric
{
    L2 = 0,
    InnerProduct = 1,
    Cosine = 2,
}

public enum EpzeroSyncMode
{
    Always = 0,
    Batch = 1,
    None = 2,
}

public readonly record struct EpzeroHit(ulong Label, float Score);

public sealed class EpzeroException(int code, string message)
    : Exception($"Epzero native error ({code}): {message}")
{
    public int Code { get; } = code;
}

internal static partial class NativeMethods
{
    private const string LibName = "epzero_c";

    static NativeMethods()
    {
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, (name, assembly, path) =>
        {
            if (name != LibName) return IntPtr.Zero;
            var overridePath = Environment.GetEnvironmentVariable("EPZERO_C_LIB");
            if (!string.IsNullOrWhiteSpace(overridePath) && NativeLibrary.TryLoad(overridePath, out var h))
                return h;
            var overrideDir = Environment.GetEnvironmentVariable("EPZERO_LIB_DIR");
            if (!string.IsNullOrWhiteSpace(overrideDir))
            {
                string file = OperatingSystem.IsWindows() ? "epzero_c.dll"
                    : OperatingSystem.IsMacOS() ? "libepzero_c.dylib" : "libepzero_c.so";
                var full = Path.Combine(overrideDir, file);
                if (NativeLibrary.TryLoad(full, out var hd)) return hd;
            }
            return NativeLibrary.TryLoad(name, assembly, path, out var def) ? def : IntPtr.Zero;
        });
    }

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr epzero_last_error();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr epzero_version();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint epzero_c_api_version();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void epzero_string_free(IntPtr s);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr epzero_store_open(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string dir,
        uint dim,
        int metric,
        nuint maxElements,
        uint m,
        uint efConstruction,
        int syncMode,
        int enableText);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_upsert(
        IntPtr store,
        ulong label,
        [In] float[] vector,
        uint dim,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? textUtf8,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? metadataJsonUtf8);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_upsert_batch(
        IntPtr store,
        nuint count,
        [In] ulong[] labels,
        [In] float[] vectors,
        uint dim,
        [In] IntPtr[]? textsUtf8,
        [In] IntPtr[]? metadatasJsonUtf8);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_remove(IntPtr store, ulong label);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_search_dense(
        IntPtr store,
        [In] float[] query,
        uint dim,
        nuint k,
        uint ef,
        [Out] ulong[] outLabels,
        [Out] float[] outScores,
        out nuint outCount);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_search_hybrid(
        IntPtr store,
        [In] float[]? query,
        uint dim,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? queryTextUtf8,
        nuint k,
        uint ef,
        double vecWeight,
        double textWeight,
        double rrfK,
        [Out] ulong[] outLabels,
        [Out] float[] outScores,
        out nuint outCount);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr epzero_store_get_metadata_json(IntPtr store, ulong label);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint epzero_store_count(IntPtr store);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_flush(IntPtr store);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int epzero_store_compact(IntPtr store);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr epzero_store_health_json(IntPtr store);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void epzero_store_close(IntPtr store);

    internal static string LastError()
    {
        var p = epzero_last_error();
        return p == IntPtr.Zero ? "unknown error" : (Marshal.PtrToStringUTF8(p) ?? "unknown error");
    }

    internal static string TakeOwnedString(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero) throw new EpzeroException(-5, LastError());
        try
        {
            return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
        }
        finally
        {
            epzero_string_free(ptr);
        }
    }
}

public static class EpzeroRuntime
{
    public static string Version()
    {
        var p = NativeMethods.epzero_version();
        return p == IntPtr.Zero ? string.Empty : (Marshal.PtrToStringUTF8(p) ?? string.Empty);
    }

    public static uint CApiVersion() => NativeMethods.epzero_c_api_version();
}

public sealed class EpzeroStore : IDisposable
{
    private IntPtr _handle;
    private readonly uint _dim;

    private EpzeroStore(IntPtr handle, uint dim)
    {
        _handle = handle;
        _dim = dim;
    }

    public static EpzeroStore Open(
        string directory,
        uint dim,
        EpzeroMetric metric = EpzeroMetric.Cosine,
        nuint maxElements = 0,
        uint m = 16,
        uint efConstruction = 200,
        EpzeroSyncMode syncMode = EpzeroSyncMode.Batch,
        bool enableText = true)
    {
        var h = NativeMethods.epzero_store_open(
            directory, dim, (int)metric, maxElements, m, efConstruction, (int)syncMode, enableText ? 1 : 0);
        if (h == IntPtr.Zero) throw new EpzeroException(-4, NativeMethods.LastError());
        return new EpzeroStore(h, dim);
    }

    public long Count
    {
        get
        {
            ThrowIfDisposed();
            return (long)NativeMethods.epzero_store_count(_handle);
        }
    }

    public void Upsert(ulong label, float[] vector, string? text = null, string? metadataJson = null)
    {
        ThrowIfDisposed();
        if (vector.Length != _dim) throw new ArgumentException($"Expected vector dim {_dim}, got {vector.Length}.");
        var rc = NativeMethods.epzero_store_upsert(_handle, label, vector, _dim, text, metadataJson);
        if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
    }

    public void UpsertBatch(
        ulong[] labels,
        float[] vectors,
        string?[]? texts = null,
        string?[]? metadatasJson = null)
    {
        ThrowIfDisposed();
        int n = labels.Length;
        long expectedLength = (long)n * _dim;
        if (vectors.Length != expectedLength)
            throw new ArgumentException($"Expected vectors length {expectedLength}, got {vectors.Length}.");
        if (texts is not null && texts.Length != n)
            throw new ArgumentException("texts length must match labels length.");
        if (metadatasJson is not null && metadatasJson.Length != n)
            throw new ArgumentException("metadatasJson length must match labels length.");
        if (n == 0) return;

        IntPtr[]? textPtrs = texts is not null ? new IntPtr[n] : null;
        IntPtr[]? metaPtrs = metadatasJson is not null ? new IntPtr[n] : null;
        try
        {
            if (textPtrs is not null && texts is not null)
            {
                for (int i = 0; i < n; i++)
                    textPtrs[i] = texts[i] is not null ? Marshal.StringToCoTaskMemUTF8(texts[i]) : IntPtr.Zero;
            }
            if (metaPtrs is not null && metadatasJson is not null)
            {
                for (int i = 0; i < n; i++)
                    metaPtrs[i] = metadatasJson[i] is not null ? Marshal.StringToCoTaskMemUTF8(metadatasJson[i]) : IntPtr.Zero;
            }
            var rc = NativeMethods.epzero_store_upsert_batch(_handle, (nuint)n, labels, vectors, _dim, textPtrs, metaPtrs);
            if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
        }
        finally
        {
            if (textPtrs is not null)
                foreach (var p in textPtrs) if (p != IntPtr.Zero) Marshal.FreeCoTaskMem(p);
            if (metaPtrs is not null)
                foreach (var p in metaPtrs) if (p != IntPtr.Zero) Marshal.FreeCoTaskMem(p);
        }
    }

    public void Remove(ulong label)
    {
        ThrowIfDisposed();
        var rc = NativeMethods.epzero_store_remove(_handle, label);
        if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
    }

    public EpzeroHit[] SearchDense(float[] query, int k, uint ef = 0)
    {
        ThrowIfDisposed();
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (query.Length != _dim) throw new ArgumentException($"Expected query dim {_dim}, got {query.Length}.");
        if (k <= 0) return Array.Empty<EpzeroHit>();
        var labels = new ulong[k];
        var scores = new float[k];
        var rc = NativeMethods.epzero_store_search_dense(_handle, query, (uint)query.Length, (nuint)k, ef, labels, scores, out var count);
        if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
        var hits = new EpzeroHit[(int)count];
        for (int i = 0; i < hits.Length; i++) hits[i] = new EpzeroHit(labels[i], scores[i]);
        return hits;
    }

    public EpzeroHit[] SearchHybrid(
        float[]? query,
        string? queryText,
        int k,
        uint ef = 0,
        double vecWeight = 1.0,
        double textWeight = 1.0,
        double rrfK = 60.0)
    {
        ThrowIfDisposed();
        if (query is not null && query.Length != _dim)
            throw new ArgumentException($"Expected query dim {_dim}, got {query.Length}.");
        if (k <= 0) return Array.Empty<EpzeroHit>();
        var labels = new ulong[k];
        var scores = new float[k];
        var rc = NativeMethods.epzero_store_search_hybrid(
            _handle, query, (uint)(query?.Length ?? 0), queryText, (nuint)k, ef, vecWeight, textWeight, rrfK, labels, scores, out var count);
        if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
        var hits = new EpzeroHit[(int)count];
        for (int i = 0; i < hits.Length; i++) hits[i] = new EpzeroHit(labels[i], scores[i]);
        return hits;
    }

    public string GetMetadataJson(ulong label)
    {
        ThrowIfDisposed();
        return NativeMethods.TakeOwnedString(NativeMethods.epzero_store_get_metadata_json(_handle, label));
    }

    public string HealthJson()
    {
        ThrowIfDisposed();
        return NativeMethods.TakeOwnedString(NativeMethods.epzero_store_health_json(_handle));
    }

    public void Flush()
    {
        ThrowIfDisposed();
        var rc = NativeMethods.epzero_store_flush(_handle);
        if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
    }

    public void Compact()
    {
        ThrowIfDisposed();
        var rc = NativeMethods.epzero_store_compact(_handle);
        if (rc != 0) throw new EpzeroException(rc, NativeMethods.LastError());
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_handle == IntPtr.Zero, this);
    }

    ~EpzeroStore()
    {
        Dispose(false);
    }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    private void Dispose(bool _)
    {
        var h = System.Threading.Interlocked.Exchange(ref _handle, IntPtr.Zero);
        if (h != IntPtr.Zero)
        {
            NativeMethods.epzero_store_close(h);
        }
    }
}
