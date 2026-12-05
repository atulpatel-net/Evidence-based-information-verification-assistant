"""Minimal, neutral AI SaaS styling for the Streamlit frontend."""

CUSTOM_CSS = """<style>
.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

.stApp label,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stRadio"] label,
.stApp [data-testid="stRadio"] p {
    color: #0F172A !important;
    font-size: 0.95rem;
}

.stApp textarea,
.stApp input[type="text"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
}

.stApp textarea::placeholder,
.stApp input[type="text"]::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.iva-header {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.15rem;
}

.iva-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.02em;
}

.iva-subtitle {
    font-size: 0.95rem;
    color: #475569;
    margin: 0;
    line-height: 1.5;
}

.iva-status-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.85rem;
}

.iva-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    border: 1px solid #E2E8F0;
    background: #F8FAFC;
    color: #334155;
}

.iva-chip-ok {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #065F46;
}

.iva-chip-warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    color: #92400E;
}

.iva-explanation-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin: 0.75rem 0 1rem 0;
}

.iva-explanation-processing {
    background: #F8FAFC;
    border: 1px dashed #CBD5E1;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    margin: 0.75rem 0 0.9rem 0;
    color: #475569;
    font-size: 0.9rem;
}

.iva-tracker-wrap {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin: 0.65rem 0 1rem 0;
    overflow-x: hidden;
}

.iva-tracker-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.5rem;
    margin-top: 0.5rem;
}

@media (max-width: 900px) {
    .iva-tracker-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 520px) {
    .iva-tracker-grid {
        grid-template-columns: 1fr;
    }
}

.iva-step {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.42rem 0.55rem;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
    background: #F8FAFC;
    min-width: 0;
    font-size: 0.78rem;
    line-height: 1.25;
}

.iva-step-completed {
    background: #F0FDF4;
    border-color: #86EFAC;
    color: #0F172A;
}

.iva-step-in_progress {
    background: #EFF6FF;
    border-color: #60A5FA;
    color: #0F172A;
    font-weight: 600;
}

.iva-step-pending {
    background: #F8FAFC;
    border-color: #E2E8F0;
    color: #94A3B8;
}

.iva-step-failed {
    background: #FEF2F2;
    border-color: #FCA5A5;
    color: #991B1B;
}

.iva-step-skipped {
    background: #F8FAFC;
    border-color: #E2E8F0;
    color: #94A3B8;
}

.iva-step-icon {
    flex: 0 0 auto;
    width: 1rem;
    height: 1rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 700;
}

.iva-icon-done {
    color: #16A34A;
}

.iva-icon-pending {
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 999px;
    background: #CBD5E1;
}

.iva-icon-failed {
    color: #DC2626;
}

@keyframes iva-spin {
    to { transform: rotate(360deg); }
}

.iva-spinner {
    width: 0.85rem;
    height: 0.85rem;
    border: 2px solid #BFDBFE;
    border-top-color: #2563EB;
    border-radius: 50%;
    animation: iva-spin 0.8s linear infinite;
}

.iva-step-label {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.iva-badge {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    white-space: nowrap;
}

.verdict-supported { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.verdict-refuted { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
.verdict-conflicting { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.verdict-insufficient { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }

.iva-evidence-item {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
}

.iva-caveat {
    font-size: 0.82rem;
    color: #475569;
    background: #F8FAFC;
    border-left: 3px solid #94A3B8;
    padding: 0.55rem 0.85rem;
    border-radius: 4px;
    margin: 0.5rem 0 0.9rem 0;
}
</style>"""

DARK_THEME_OVERRIDES = """<style>
.stApp {
    background-color: #0F172A !important;
    color: #F8FAFC !important;
}

.stApp label,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stRadio"] label,
.stApp [data-testid="stRadio"] p,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li {
    color: #F8FAFC !important;
}

.stApp textarea,
.stApp input[type="text"] {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border-color: #334155 !important;
}

.stApp textarea::placeholder,
.stApp input[type="text"]::placeholder {
    color: #94A3B8 !important;
}

.iva-header,
.iva-explanation-card,
.iva-tracker-wrap {
    background: #1E293B !important;
    border-color: #334155 !important;
}

.iva-title,
.iva-step-completed,
.iva-step-in_progress {
    color: #F8FAFC !important;
}

.iva-subtitle,
.iva-caveat {
    color: #CBD5E1 !important;
}

.iva-evidence-item,
.iva-caveat,
.iva-explanation-processing,
.iva-step-pending,
.iva-step-skipped {
    background: #0F172A !important;
    border-color: #334155 !important;
}

.iva-step-completed {
    background: #064E3B !important;
    border-color: #10B981 !important;
}

.iva-step-in_progress {
    background: #1E3A8A !important;
    border-color: #3B82F6 !important;
}

.iva-chip {
    background: #0F172A !important;
    border-color: #334155 !important;
    color: #E2E8F0 !important;
}
</style>"""
