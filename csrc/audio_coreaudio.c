/*
 * Direct CoreAudio `AudioUnit` (`kAudioUnitSubType_DefaultOutput`) real-time audio backend for macOS.
 * Bypasses SDL2's audio conversion/buffering layer completely (~2.67 ms hardware IO quantum @ 48 kHz).
 */

#include "audio_coreaudio.h"

#if defined(__APPLE__)

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct XbCoreAudio {
    AudioComponentInstance unit;
    XbCoreAudioPullFn pull_fn;
    void *userdata;
    uint32_t channels;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown CoreAudio error");
    }
}

static void set_os_err(char *buf, size_t len, const char *prefix, OSStatus st) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s (OSStatus %d)", prefix, (int)st);
    }
}

static OSStatus coreaudio_render_cb(
    void *inRefCon,
    AudioUnitRenderActionFlags *ioActionFlags,
    const AudioTimeStamp *inTimeStamp,
    UInt32 inBusNumber,
    UInt32 inNumberFrames,
    AudioBufferList *ioData
) {
    (void)ioActionFlags;
    (void)inTimeStamp;
    (void)inBusNumber;

    XbCoreAudio *ca = (XbCoreAudio *)inRefCon;
    if (!ca || !ioData || ioData->mNumberBuffers == 0) {
        return noErr;
    }

    AudioBuffer *buf = &ioData->mBuffers[0];
    if (!buf->mData || buf->mDataByteSize == 0) {
        return noErr;
    }

    size_t max_floats = buf->mDataByteSize / sizeof(float);
    size_t wanted_floats = (size_t)inNumberFrames * (size_t)ca->channels;
    size_t num_floats = wanted_floats < max_floats ? wanted_floats : max_floats;

    if (ca->pull_fn && num_floats > 0) {
        ca->pull_fn(ca->userdata, (float *)buf->mData, num_floats);
    } else {
        memset(buf->mData, 0, buf->mDataByteSize);
    }
    return noErr;
}

static void try_set_low_latency_buffer_frames(uint32_t preferred_frames) {
    if (preferred_frames == 0) {
        return;
    }
    AudioObjectPropertyAddress dev_addr = {
        kAudioHardwarePropertyDefaultOutputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    AudioDeviceID dev_id = kAudioObjectUnknown;
    UInt32 prop_size = sizeof(dev_id);
    if (AudioObjectGetPropertyData(
            kAudioObjectSystemObject,
            &dev_addr,
            0,
            NULL,
            &prop_size,
            &dev_id) != noErr ||
        dev_id == kAudioObjectUnknown) {
        return;
    }

    AudioObjectPropertyAddress buf_addr = {
        kAudioDevicePropertyBufferFrameSize,
        kAudioDevicePropertyScopeOutput,
        kAudioObjectPropertyElementMain
    };
    UInt32 frames = preferred_frames;
    (void)AudioObjectSetPropertyData(dev_id, &buf_addr, 0, NULL, sizeof(frames), &frames);
}

XbCoreAudio *xb_coreaudio_start(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t preferred_frames,
    XbCoreAudioPullFn pull_fn,
    void *userdata,
    char *err_buf,
    size_t err_buf_len
) {
    if (!pull_fn || sample_rate == 0 || channels == 0) {
        set_err(err_buf, err_buf_len, "Invalid CoreAudio parameters");
        return NULL;
    }

    AudioComponentDescription desc;
    memset(&desc, 0, sizeof(desc));
    desc.componentType = kAudioUnitType_Output;
    desc.componentSubType = kAudioUnitSubType_DefaultOutput;
    desc.componentManufacturer = kAudioUnitManufacturer_Apple;

    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp) {
        set_err(err_buf, err_buf_len, "No CoreAudio DefaultOutput component found");
        return NULL;
    }

    XbCoreAudio *ca = (XbCoreAudio *)calloc(1, sizeof(XbCoreAudio));
    if (!ca) {
        set_err(err_buf, err_buf_len, "Out of memory allocating XbCoreAudio");
        return NULL;
    }
    ca->pull_fn = pull_fn;
    ca->userdata = userdata;
    ca->channels = channels;

    OSStatus st = AudioComponentInstanceNew(comp, &ca->unit);
    if (st != noErr || !ca->unit) {
        free(ca);
        set_os_err(err_buf, err_buf_len, "AudioComponentInstanceNew failed", st);
        return NULL;
    }

    // Request interleaved Float32 stereo at 48 kHz on the output unit's input scope
    AudioStreamBasicDescription asbd;
    memset(&asbd, 0, sizeof(asbd));
    asbd.mSampleRate = (Float64)sample_rate;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    asbd.mBytesPerPacket = channels * sizeof(float);
    asbd.mFramesPerPacket = 1;
    asbd.mBytesPerFrame = channels * sizeof(float);
    asbd.mChannelsPerFrame = channels;
    asbd.mBitsPerChannel = 32;

    st = AudioUnitSetProperty(
        ca->unit,
        kAudioUnitProperty_StreamFormat,
        kAudioUnitScope_Input,
        0,
        &asbd,
        sizeof(asbd)
    );
    if (st != noErr) {
        AudioComponentInstanceDispose(ca->unit);
        free(ca);
        set_os_err(err_buf, err_buf_len, "AudioUnitSetProperty(StreamFormat) failed", st);
        return NULL;
    }

    AURenderCallbackStruct cb_struct;
    cb_struct.inputProc = coreaudio_render_cb;
    cb_struct.inputProcRefCon = ca;
    st = AudioUnitSetProperty(
        ca->unit,
        kAudioUnitProperty_SetRenderCallback,
        kAudioUnitScope_Input,
        0,
        &cb_struct,
        sizeof(cb_struct)
    );
    if (st != noErr) {
        AudioComponentInstanceDispose(ca->unit);
        free(ca);
        set_os_err(err_buf, err_buf_len, "AudioUnitSetProperty(SetRenderCallback) failed", st);
        return NULL;
    }

    // Best-effort 128-frame (2.67 ms) IO buffer request before starting
    try_set_low_latency_buffer_frames(preferred_frames);

    st = AudioUnitInitialize(ca->unit);
    if (st != noErr) {
        AudioComponentInstanceDispose(ca->unit);
        free(ca);
        set_os_err(err_buf, err_buf_len, "AudioUnitInitialize failed", st);
        return NULL;
    }

    st = AudioOutputUnitStart(ca->unit);
    if (st != noErr) {
        AudioUnitUninitialize(ca->unit);
        AudioComponentInstanceDispose(ca->unit);
        free(ca);
        set_os_err(err_buf, err_buf_len, "AudioOutputUnitStart failed", st);
        return NULL;
    }

    return ca;
}

void xb_coreaudio_stop(XbCoreAudio *ca) {
    if (!ca) {
        return;
    }
    if (ca->unit) {
        AudioOutputUnitStop(ca->unit);
        AudioUnitUninitialize(ca->unit);
        AudioComponentInstanceDispose(ca->unit);
        ca->unit = NULL;
    }
    free(ca);
}

#endif /* __APPLE__ */
